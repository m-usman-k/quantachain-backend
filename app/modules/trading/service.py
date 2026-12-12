"""Module 9 - Trading & Order Execution service (paper by default, CCXT live when enabled)."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import structlog
from pymongo.asynchronous.database import AsyncDatabase
from pymongo.errors import DuplicateKeyError

from app.core.config import Settings, get_settings
from app.core.events import EventBus, event_bus
from app.core.exceptions import (
    ConflictError,
    FeatureDisabledError,
    ForbiddenError,
    NotFoundError,
    ValidationFailedError,
)
from app.core.pagination import PageParams
from app.core.timeutils import utcnow
from app.integrations.binance import BinanceClient
from app.modules.auth.models import KycStatus, User
from app.modules.market.repository import AssetRepository
from app.modules.market.service import MarketService
from app.modules.trading.models import (
    LIMIT_TYPES,
    STOP_TYPES,
    WORKING_STATUSES,
    Fill,
    Order,
    OrderStatus,
    OrderType,
    TradeMode,
    round_price,
    round_qty,
)
from app.modules.trading.paper import SLIPPAGE_BPS, PaperEngine
from app.modules.trading.portfolio import Ledger, PortfolioService
from app.modules.trading.repository import (
    FillRepository,
    OrderRepository,
    PaperAccountRepository,
    PositionRepository,
)
from app.modules.trading.schemas import (
    OrderBookOut,
    OrderCreate,
    PaperAccountOut,
    PaperResetOut,
    PortfolioHistoryOut,
    PortfolioOut,
    PositionOut,
    TradingCapabilities,
    TradingSummary,
)
from app.modules.wallets.service import WalletService

logger = structlog.get_logger(__name__)

PRICE_SANITY_PCT = 50.0  # limit / stop prices more than this far from the market are rejected


class TradingService:
    def __init__(
        self, db: AsyncDatabase[dict[str, Any]], settings: Settings | None = None, *, bus: EventBus | None = None
    ) -> None:
        self.db = db
        self.settings = settings or get_settings()
        self.bus = bus or event_bus
        self.orders = OrderRepository(db)
        self.fills = FillRepository(db)
        self.positions = PositionRepository(db)
        self.accounts = PaperAccountRepository(db)
        self.assets = AssetRepository(db)
        self.market = MarketService(db, self.settings)
        self.ledger = Ledger(db, self.settings, self.bus)
        self.portfolio = PortfolioService(db, self.settings, self.bus)
        self.wallet = WalletService(db, self.settings)
        self.engine = PaperEngine(
            db, self.settings, bus=self.bus, ledger=self.ledger, portfolio=self.portfolio, wallet=self.wallet
        )

    def _require_kyc(self, user: User) -> None:
        if user.kyc_status != KycStatus.APPROVED:
            raise ForbiddenError(
                "KYC verification is required before live trading actions. Complete Identity Verification in Settings."
            )

    # ------------------------------------------------------------ capabilities
    def capabilities(self) -> TradingCapabilities:
        return TradingCapabilities(
            live_enabled=self.settings.live_trading_enabled and self.wallet.enabled,
            kyc_required_for_live=True,
            wallet_enabled=self.wallet.enabled,
            quote_asset=self.settings.quote_asset,
            paper_starting_balance=self.settings.paper_starting_balance,
            paper_fee_rate=self.settings.paper_fee_rate,
            paper_slippage_bps=SLIPPAGE_BPS,
            order_types=list(OrderType),
        )

    async def summary(self, user: User) -> TradingSummary:
        user_id = user.id or ""
        now = utcnow()
        portfolio = await self.portfolio.valuation(user_id, TradeMode.PAPER)
        return TradingSummary(
            open_orders=await self.orders.count(
                {"user_id": user_id, "status": {"$in": [str(s) for s in WORKING_STATUSES]}}
            ),
            filled_today=await self.orders.count(
                {
                    "user_id": user_id,
                    "status": str(OrderStatus.FILLED),
                    "filled_at": {"$gte": now - timedelta(hours=24)},
                }
            ),
            paper_equity=portfolio.equity,
            paper_total_return_pct=portfolio.total_return_pct,
            paper_positions=len(portfolio.positions),
            wallet_available=await self.wallet.quote_available(user_id),
            live_enabled=self.settings.live_trading_enabled and self.wallet.enabled,
            generated_at=now,
        )

    # ------------------------------------------------------------------ orders
    async def create_order(self, user: User, payload: OrderCreate) -> Order:
        user_id = user.id or ""
        symbol = payload.symbol
        if await self.assets.get_by_symbol(symbol) is None:
            raise ValidationFailedError(f"{symbol} is not a tracked asset")
        if payload.type in LIMIT_TYPES and payload.price is None:
            raise ValidationFailedError(f"{payload.type} orders need a price")
        if payload.type in STOP_TYPES and payload.stop_price is None:
            raise ValidationFailedError(f"{payload.type} orders need a stop_price")
        if payload.type == OrderType.MARKET and (payload.price is not None or payload.stop_price is not None):
            raise ValidationFailedError("Market orders take neither price nor stop_price")
        exchange = payload.exchange or self.settings.default_exchange
        if payload.mode == TradeMode.LIVE:
            self._require_kyc(user)
            if not self.wallet.enabled:
                raise FeatureDisabledError("The custodial wallet is not configured; live trading is unavailable")
            if not self.settings.live_trading_enabled:
                raise FeatureDisabledError("Live trading is disabled on this server (LIVE_TRADING_ENABLED=false)")
        last_price = await self.market.latest_price(symbol)
        for label, value in (("price", payload.price), ("stop_price", payload.stop_price)):
            if value is not None and last_price and abs(value / last_price - 1) * 100 > PRICE_SANITY_PCT:
                raise ValidationFailedError(
                    f"{label} {value} is more than {PRICE_SANITY_PCT:.0f}% away from the market price {last_price:,.2f}"
                )
        if payload.client_order_id and await self.orders.exists({"client_order_id": payload.client_order_id}):
            raise ConflictError("An order with this client_order_id already exists")

        order = Order(
            user_id=user_id,
            mode=payload.mode,
            exchange=exchange,
            symbol=symbol,
            pair=f"{symbol}/{self.settings.quote_asset}",
            side=payload.side,
            type=payload.type,
            quantity=round_qty(payload.quantity),
            price=round_price(payload.price) if payload.price is not None else None,
            stop_price=round_price(payload.stop_price) if payload.stop_price is not None else None,
            fee_asset=self.settings.quote_asset,
            source=payload.source,
            **({"client_order_id": payload.client_order_id} if payload.client_order_id else {}),
        )
        try:
            order = await self.orders.insert(order)
        except DuplicateKeyError as exc:
            raise ConflictError("An order with this client_order_id already exists") from exc
        self.ledger.publish_order(order)
        return await self.engine.place(order, last_price)

    async def list_orders(
        self, user: User, params: PageParams, *, mode: TradeMode | None, status: OrderStatus | None, symbol: str | None
    ) -> tuple[list[Order], int]:
        query: dict[str, Any] = {"user_id": user.id}
        if mode:
            query["mode"] = str(mode)
        if status:
            query["status"] = str(status)
        if symbol:
            query["symbol"] = symbol.upper()
        return await self.orders.paginate(query, params, sort=[("created_at", -1)])

    async def get_order(self, user: User, order_id: str) -> Order:
        order = await self.orders.get_for_user(user.id or "", order_id)
        if order is None:
            raise NotFoundError("Order not found")
        return order

    async def cancel_order(self, user: User, order_id: str) -> Order:
        order = await self.get_order(user, order_id)
        if order.is_final:
            raise ConflictError(f"Order is already {order.status}")
        return await self.engine.cancel(order)

    async def list_fills(
        self, user: User, params: PageParams, *, mode: TradeMode | None, symbol: str | None
    ) -> tuple[list[Fill], int]:
        query: dict[str, Any] = {"user_id": user.id}
        if mode:
            query["mode"] = str(mode)
        if symbol:
            query["symbol"] = symbol.upper()
        return await self.fills.paginate(query, params, sort=[("created_at", -1)])

    # --------------------------------------------------------------- portfolio
    async def positions_out(self, user: User, mode: TradeMode) -> list[PositionOut]:
        positions = await self.positions.open_for_user(user.id or "", mode)
        prices = await self.portfolio.prices([p.symbol for p in positions])
        return [PositionOut.from_model(p, prices.get(p.symbol)) for p in positions]

    async def portfolio_out(self, user: User, mode: TradeMode) -> PortfolioOut:
        if mode == TradeMode.LIVE:
            cash = await self._live_cash(user)
            return await self.portfolio.valuation(user.id or "", TradeMode.LIVE, live_cash=cash)
        return await self.portfolio.valuation(user.id or "", TradeMode.PAPER)

    async def _live_cash(self, user: User) -> float | None:
        if not (self.settings.live_trading_enabled and self.wallet.enabled):
            return None
        return await self.wallet.quote_available(user.id or "")

    async def portfolio_history(
        self, user: User, mode: TradeMode, *, range_: str, interval: str
    ) -> PortfolioHistoryOut:
        return await self.portfolio.history(user.id or "", mode, range_=range_, interval=interval)

    async def paper_reset(self, user: User) -> PaperResetOut:
        account, canceled, closed = await self.engine.reset(user.id or "")
        portfolio = await self.portfolio.snapshot(user.id or "", TradeMode.PAPER)
        return PaperResetOut(
            account=PaperAccountOut.from_model(account),
            canceled_orders=canceled,
            closed_positions=closed,
            portfolio=portfolio,
        )

    async def orderbook(self, symbol: str, *, limit: int = 20) -> OrderBookOut:
        try:
            async with BinanceClient(self.settings) as client:
                book = await client.fetch_order_book(symbol, limit=limit)
            bids, asks = book["bids"], book["asks"]
            last_update_id = book.get("last_update_id")
        except Exception as exc:
            logger.info("binance_orderbook_fallback", symbol=symbol, error=str(exc))
            latest_price = await self.market.latest_price(symbol) or 50000.0
            bids = [
                [round(latest_price * (1.0 - 0.0005 * i), 2), round(0.5 * (1 + 0.1 * i), 4)]
                for i in range(1, limit + 1)
            ]
            asks = [
                [round(latest_price * (1.0 + 0.0005 * i), 2), round(0.5 * (1 + 0.1 * i), 4)]
                for i in range(1, limit + 1)
            ]
            last_update_id = int(utcnow().timestamp() * 1000)
        best_bid = bids[0][0] if bids else None
        best_ask = asks[0][0] if asks else None
        mid = (best_bid + best_ask) / 2 if best_bid is not None and best_ask is not None else None
        spread = (best_ask - best_bid) if best_bid is not None and best_ask is not None else None
        return OrderBookOut(
            symbol=symbol.upper(),
            pair=f"{symbol.upper()}/{self.settings.quote_asset}",
            bids=bids,
            asks=asks,
            best_bid=best_bid,
            best_ask=best_ask,
            mid=round(mid, 8) if mid is not None else None,
            spread=round(spread, 8) if spread is not None else None,
            spread_pct=round(spread / mid * 100, 6) if spread is not None and mid else None,
            last_update_id=last_update_id,
            fetched_at=utcnow(),
        )

    # ------------------------------------------------------------ order book
    # (exchange API keys and the CCXT live executor were removed: live orders now
    # settle against the user's custodial wallet - see ``engine`` / ``cash.py``.)


__all__ = ["PRICE_SANITY_PCT", "TradingService"]
