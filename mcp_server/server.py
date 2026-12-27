"""Official MCP SDK server exposing the existing Twiggy commerce operations.

The Streamable HTTP app is mounted into ``backend.main:app`` at ``/mcp``.
Authentication is checked for every HTTP request before the MCP protocol
handler sees it, and the validated existing user plus SQLAlchemy session are
available only for that request's tool calls.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from contextvars import ContextVar
import json
from typing import Any

from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, Field
from starlette.responses import JSONResponse

from backend.auth import hash_token
from backend.cart import add_item, get_cart_details
from backend.commerce import (
    calculate_distance_km,
    estimate_delivery_eta,
    get_restaurant_menu,
    search_restaurants as backend_search_restaurants,
)
from backend.database import SessionLocal
from backend.models import User
from backend.orders import (
    cancel_order as backend_cancel_order,
    place_order as backend_place_order,
    preview_cancel_order,
    preview_order as backend_preview_order,
    track_order as backend_track_order,
)


class RestaurantItem(BaseModel):
    id: str
    name: str
    city: str
    cuisine: str | None = None
    rating: float | None = None
    is_open: bool
    price_band: int | None = None
    distance_km: float | None = None
    estimated_travel_minutes: int | None = None


class RestaurantSearchOutput(BaseModel):
    restaurants: list[RestaurantItem]
    count: int


class DishItem(BaseModel):
    id: str
    restaurant_id: str
    name: str
    veg_type: str | None = None
    jain_friendly: bool | None = None
    spice_level: int | None = None
    allergens: list[str] = Field(default_factory=list)
    price: float
    prep_minutes: int | None = None
    rating: float | None = None


class MenuOutput(BaseModel):
    restaurant_id: str
    items: list[DishItem]
    count: int


class CartItemOutput(BaseModel):
    dish_id: str
    name: str
    quantity: int
    unit_price: float
    item_total: float
    is_allowed: bool
    validation_message: str | None = None


class CartOutput(BaseModel):
    cart_id: int
    items: list[CartItemOutput]
    subtotal: float
    item_count: int
    budget: float | None = None
    remaining_budget: float | None = None
    over_budget: bool = False


class MutationOutput(BaseModel):
    message: str
    dish_id: str
    quantity: int
    cart: CartOutput


class OrderLineOutput(BaseModel):
    dish_id: str
    restaurant_id: str
    name: str
    quantity: int
    unit_price: float
    item_total: float


class OrderPreviewOutput(BaseModel):
    message: str
    confirmation_id: str
    expires_in_minutes: int
    items: list[OrderLineOutput]
    subtotal: float
    requires_user_confirmation: bool
    budget_confirmation_required: bool
    next_step: str


class OrderOutput(BaseModel):
    order_id: int
    status: str
    message: str


class CancellationOutput(BaseModel):
    order_id: int
    status: str
    message: str
    confirmation_id: str | None = None
    expires_in_minutes: int | None = None
    requires_user_confirmation: bool = False


class UserContext(BaseModel):
    """Request-local identity; never accepted as a tool argument."""

    user_id: int


_request_context: ContextVar[tuple[Any, User] | None] = ContextVar(
    "twiggy_mcp_request_context", default=None
)


def _db_user() -> tuple[Any, User]:
    context = _request_context.get()
    if context is None:
        raise PermissionError("An authenticated MCP request is required")
    return context


mcp = FastMCP(
    "Twiggy Genie",
    instructions=(
        "Use these tools for real restaurant and food ordering operations. "
        "Tool results are scoped to the authenticated Twiggy Genie user. "
        "Always show an order preview and obtain explicit user confirmation "
        "before calling place_order. Always preview cancellation and obtain "
        "explicit confirmation before calling cancel_order."
    ),
    streamable_http_path="/mcp",
    stateless_http=True,
    json_response=True,
)


@mcp.tool()
def search_restaurants(
    city: str | None = None,
    cuisine: str | None = None,
    min_rating: float | None = Field(default=None, ge=0, le=5),
    max_price_band: int | None = Field(default=None, ge=1, le=4),
    latitude: float | None = Field(default=None, ge=-90, le=90),
    longitude: float | None = Field(default=None, ge=-180, le=180),
    radius_km: float | None = Field(default=None, gt=0, le=100),
) -> RestaurantSearchOutput:
    """Search open restaurants by city, cuisine, rating, price or location."""
    db, user = _db_user()
    if (latitude is None) != (longitude is None):
        raise ValueError("Provide both latitude and longitude for location search")
    if radius_km is not None and latitude is None:
        raise ValueError("Coordinates are required when setting radius_km")
    rows = backend_search_restaurants(
        db,
        city=city or (None if latitude is not None else user.city),
        cuisine=cuisine,
        min_rating=min_rating,
        max_price_band=max_price_band,
        user_lat=latitude,
        user_lng=longitude,
        radius_km=radius_km,
    )
    items = []
    for row in rows:
        result = RestaurantItem(
            id=row.id,
            name=row.name,
            city=row.city,
            cuisine=row.cuisine,
            rating=row.rating,
            is_open=bool(row.is_open),
            price_band=row.price_band,
        )
        if latitude is not None and longitude is not None:
            result.distance_km = round(
                calculate_distance_km(latitude, longitude, row.lat, row.lng), 2
            )
            result.estimated_travel_minutes = estimate_delivery_eta(
                row, latitude, longitude
            )
        items.append(result)
    return RestaurantSearchOutput(restaurants=items, count=len(items))


@mcp.tool()
def get_menu(restaurant_id: str) -> MenuOutput:
    """Get a restaurant menu filtered by this user's diet and allergens."""
    db, user = _db_user()
    dishes = get_restaurant_menu(
        db,
        restaurant_id,
        diet=user.diet,
        jain_only=user.diet == "jain",
        exclude_allergens=json.loads(user.allergens or "[]"),
    )
    if dishes is None:
        raise ValueError("Restaurant not found")
    items = [
        DishItem(
            id=dish.id,
            restaurant_id=dish.restaurant_id,
            name=dish.name,
            veg_type=dish.veg_type,
            jain_friendly=dish.jain_friendly,
            spice_level=dish.spice_level,
            allergens=json.loads(dish.allergens or "[]"),
            price=float(dish.price or 0),
            prep_minutes=dish.prep_minutes,
            rating=dish.rating,
        )
        for dish in dishes
    ]
    return MenuOutput(restaurant_id=restaurant_id, items=items, count=len(items))


@mcp.tool()
def add_to_cart(
    dish_id: str,
    quantity: int = Field(default=1, ge=1, le=20),
    budget_confirmation: bool = False,
) -> MutationOutput:
    """Add a safe menu item to the user's cart, enforcing budget rules."""
    db, user = _db_user()
    item, error = add_item(
        db, user, dish_id, quantity, budget_confirmation=budget_confirmation
    )
    if error:
        raise ValueError(error)
    return MutationOutput(
        message="Item added to cart successfully",
        dish_id=item.dish_id,
        quantity=item.quantity,
        cart=CartOutput(**get_cart_details(db, user)),
    )


@mcp.tool()
def view_cart() -> CartOutput:
    """View the authenticated user's cart, budget and item validation."""
    db, user = _db_user()
    return CartOutput(**get_cart_details(db, user))


@mcp.tool()
def preview_order() -> OrderPreviewOutput:
    """Validate the cart and create a short-lived order confirmation token."""
    db, user = _db_user()
    result, error = backend_preview_order(db, user)
    if error:
        raise ValueError(error)
    return OrderPreviewOutput(**result)


@mcp.tool()
def place_order(
    confirmation_id: str = Field(min_length=10, max_length=200),
    user_confirmed: bool = False,
    additional_budget_confirmation: bool = False,
) -> OrderOutput:
    """Place an order with its preview token and explicit user confirmation."""
    db, user = _db_user()
    result, error = backend_place_order(
        db,
        user,
        confirmation_id,
        additional_budget_confirmation=additional_budget_confirmation,
        user_confirmed=user_confirmed,
    )
    if error:
        raise ValueError(error)
    return OrderOutput(
        order_id=result["order_id"],
        status=result["status"],
        message=result["message"],
    )


@mcp.tool()
def track_order(order_id: int = Field(gt=0)) -> OrderOutput:
    """Get status for an order belonging to the authenticated user."""
    db, user = _db_user()
    result, error = backend_track_order(db, user, order_id)
    if error:
        raise ValueError(error)
    return OrderOutput(
        order_id=result["order_id"],
        status=result["status"],
        message=result.get("message", f"Order {order_id} is {result['status'].lower()}"),
    )


@mcp.tool()
def cancel_order(
    order_id: int = Field(gt=0),
    confirmation_id: str | None = Field(default=None, min_length=20, max_length=200),
    user_confirmed: bool = False,
) -> CancellationOutput:
    """Preview cancellation, then cancel only with its token and user confirmation."""
    db, user = _db_user()
    if not confirmation_id:
        result, error = preview_cancel_order(db, user, order_id)
        if error:
            raise ValueError(error)
        return CancellationOutput(
            order_id=result["order_id"],
            status=result["status"],
            message=result["next_step"],
            confirmation_id=result["confirmation_id"],
            expires_in_minutes=result["expires_in_minutes"],
            requires_user_confirmation=True,
        )
    if not user_confirmed:
        raise ValueError(
            "Explicit user confirmation is required before cancelling the order"
        )
    result, error = backend_cancel_order(db, user, order_id, confirmation_id)
    if error:
        raise ValueError(error)
    return CancellationOutput(
        order_id=result["order_id"],
        status=result["status"],
        message=result["message"],
        requires_user_confirmation=False,
    )


class BearerAuthenticatedASGI:
    """Validate the existing Twiggy bearer token on every MCP HTTP request."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        if scope.get("path") != "/mcp":
            response = JSONResponse({"detail": "Not Found"}, status_code=404)
            await response(scope, receive, send)
            return
        authorization = next(
            (
                value.decode("latin-1")
                for key, value in scope.get("headers", [])
                if key.lower() == b"authorization"
            ),
            "",
        )
        scheme, separator, raw_token = authorization.partition(" ")
        if not separator or scheme.casefold() != "bearer" or not raw_token.strip():
            response = JSONResponse(
                {"error": "A valid Twiggy Genie bearer token is required"},
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
            )
            await response(scope, receive, send)
            return

        db = SessionLocal()
        token = raw_token.strip()
        user = db.query(User).filter(User.token_hash == hash_token(token)).first()
        if user is None:
            db.close()
            response = JSONResponse(
                {"error": "Invalid authentication token"},
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
            )
            await response(scope, receive, send)
            return

        context_token = _request_context.set((db, user))
        try:
            await self.app(scope, receive, send)
        finally:
            _request_context.reset(context_token)
            db.close()


mcp_asgi_app = BearerAuthenticatedASGI(mcp.streamable_http_app())


@asynccontextmanager
async def mcp_lifespan(_app):
    """Start the official SDK's Streamable HTTP session manager."""
    async with mcp.session_manager.run():
        yield
