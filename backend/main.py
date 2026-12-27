
from fastapi import FastAPI, Depends, HTTPException, Query
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, EmailStr
from sqlalchemy.orm import Session
from sqlalchemy.exc import IntegrityError
from typing import Literal
from functools import lru_cache
import logging
import json
import os
from pathlib import Path
from uuid import uuid4

from backend.database import Base, engine, get_db
from backend.models import User, Cart, Dish
from backend.auth import (
    generate_token,
    hash_token,
    hash_password,
    verify_password
)
from backend.commerce import (
    search_restaurants,
    get_restaurant_menu,
    calculate_distance_km,
    estimate_delivery_eta,
)
from backend.cart import (
    add_item,
    get_cart_details,
    update_item_quantity,
    remove_item
)
from backend.orders import (
    preview_order,
    place_order,
    track_order,
    advance_order_status,
    cancel_order,
    preview_cancel_order,
)
from mcp_server.server import mcp_asgi_app, mcp_lifespan
from backend.agent import (
    AgentConfigurationError,
    AgentInferenceError,
    AgentModelUnavailable,
    AgentProviderUnavailable,
    build_agent,
    invoke_agent,
)
Base.metadata.create_all(bind=engine)

app = FastAPI(
    title="Twiggy Genie API",
    description="AI-powered food ordering backend",
    version="1.0.0",
    lifespan=mcp_lifespan,
)

allowed_origins = [
    origin.strip()
    for origin in os.getenv(
        "TWIGGY_CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)

security = HTTPBearer()
logger = logging.getLogger("twiggy_genie")


@lru_cache(maxsize=1)
def get_agent_graph():
    """Build once per process; credentials are read from the environment."""
    try:
        return build_agent()
    except AgentConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except AgentProviderUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except AgentModelUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except AgentInferenceError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


class EvalTokenRequest(BaseModel):
    diet: Literal["veg", "jain", "eggetarian", "nonveg"]
    allergens: list[str] = Field(default_factory=list)
    city: str = Field(min_length=1)
    budget: float = Field(default=500, gt=0)


class TokenResponse(BaseModel):
    token: str

class AddCartItemRequest(BaseModel):
    dish_id: str
    quantity: int = Field(default=1, ge=1, le=20)
    budget_confirmation: bool = False


class UpdateCartItemRequest(BaseModel):
    quantity: int = Field(ge=1, le=20)
    budget_confirmation: bool = False


class CancelOrderRequest(BaseModel):
    confirmation_id: str = Field(min_length=20, max_length=200)
class PlaceOrderRequest(BaseModel):
    confirmation_id: str = Field(min_length=10)
    user_confirmed: bool = False
    additional_budget_confirmation: bool = False
class SignupRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8)
    diet: Literal["veg", "jain", "eggetarian", "nonveg"]
    allergens: list[str] = Field(default_factory=list)
    city: str
    budget: float = Field(default=500, gt=0)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=3000)
    session_id: str = Field(default_factory=lambda: uuid4().hex, min_length=1, max_length=100)
    latitude: float | None = Field(default=None, ge=-90, le=90)
    longitude: float | None = Field(default=None, ge=-180, le=180)
    radius_km: float | None = Field(default=None, gt=0, le=100)


class ChatResponse(BaseModel):
    session_id: str
    message: str
    intent: str
    results: list[dict] = Field(default_factory=list)
    cart: dict | None = None
    needs_confirmation: bool = False
    error: str | None = None


def create_user_token(db: Session, user: User):
    raw_token = generate_token()
    user.token_hash = hash_token(raw_token)
    db.commit()
    return raw_token


@app.get("/")
def home():
    return {
        "message": "Welcome to Twiggy Genie API",
        "status": "running"
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/api/eval/token", response_model=TokenResponse)
def create_eval_token(
    request: EvalTokenRequest,
    db: Session = Depends(get_db)
):
    user = User(
        diet=request.diet,
        allergens=json.dumps(request.allergens),
        city=request.city.strip(),
        budget=request.budget
    )

    db.add(user)
    db.flush()

    db.add(Cart(user_id=user.id))

    raw_token = generate_token()
    user.token_hash = hash_token(raw_token)

    db.commit()

    return {"token": raw_token}


@app.post("/api/auth/signup", response_model=TokenResponse)
def signup(
    request: SignupRequest,
    db: Session = Depends(get_db)
):
    existing = db.query(User).filter(
        User.email == request.email
    ).first()

    if existing:
        raise HTTPException(
            status_code=409,
            detail="Email already registered"
        )

    user = User(
        email=str(request.email),
        password_hash=hash_password(request.password),
        diet=request.diet,
        allergens=json.dumps(request.allergens),
        city=request.city.strip(),
        budget=request.budget
    )

    db.add(user)
    db.flush()

    db.add(Cart(user_id=user.id))

    raw_token = generate_token()
    user.token_hash = hash_token(raw_token)

    db.commit()

    return {"token": raw_token}


@app.post("/api/auth/login", response_model=TokenResponse)
def login(
    request: LoginRequest,
    db: Session = Depends(get_db)
):
    user = db.query(User).filter(
        User.email == str(request.email)
    ).first()

    if not user or not user.password_hash:
        raise HTTPException(
            status_code=401,
            detail="Invalid email or password"
        )

    if not verify_password(
        request.password,
        user.password_hash
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid email or password"
        )

    raw_token = create_user_token(db, user)

    return {"token": raw_token}


def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security),
    db: Session = Depends(get_db)
):
    token = credentials.credentials
    token_digest = hash_token(token)

    user = db.query(User).filter(
        User.token_hash == token_digest
    ).first()

    if not user:
        raise HTTPException(
            status_code=401,
            detail="Invalid authentication token"
        )

    return user


@app.get("/api/auth/me")
def get_profile(
    user: User = Depends(get_current_user)
):
    return {
        "user_id": user.id,
        "email": user.email,
        "diet": user.diet,
        "allergens": json.loads(user.allergens or "[]"),
        "city": user.city,
        "budget": user.budget
    }


@app.post("/api/chat", response_model=ChatResponse)
def api_chat(
    request: ChatRequest,
    graph=Depends(get_agent_graph),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    if (request.latitude is None) != (request.longitude is None):
        raise HTTPException(
            status_code=422,
            detail="Provide both latitude and longitude for location search",
        )
    if request.radius_km is not None and request.latitude is None:
        raise HTTPException(
            status_code=422,
            detail="Provide latitude and longitude when setting radius_km",
        )
    try:
        result = invoke_agent(
            graph,
            message=request.message.strip(),
            db=db,
            user=user,
            session_id=request.session_id,
            latitude=request.latitude,
            longitude=request.longitude,
            radius_km=request.radius_km,
        )
    except AgentConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (AgentProviderUnavailable, AgentModelUnavailable) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except AgentInferenceError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Twiggy Genie agent request failed")
        raise HTTPException(
            status_code=502,
            detail="I couldn't complete that request right now. Please try again.",
        ) from exc
    return {"session_id": request.session_id, **result}

@app.get("/api/restaurants")
def api_search_restaurants(
    city: str = None,
    cuisine: str = None,
    min_rating: float = None,
    max_price_band: int = None,
    latitude: float | None = Query(default=None, ge=-90, le=90),
    longitude: float | None = Query(default=None, ge=-180, le=180),
    radius_km: float | None = Query(default=None, gt=0, le=100),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user)
):

    if (latitude is None) != (longitude is None):
        raise HTTPException(
            status_code=422,
            detail="Provide both latitude and longitude for location search",
        )
    if radius_km is not None and latitude is None:
        raise HTTPException(
            status_code=422,
            detail="Provide latitude and longitude when setting radius_km",
        )

    restaurants = search_restaurants(
        db=db,
        city=city or (None if latitude is not None else user.city),
        cuisine=cuisine,
        min_rating=min_rating,
        max_price_band=max_price_band,
        user_lat=latitude,
        user_lng=longitude,
        radius_km=radius_km,
    )

    results = []
    for restaurant in restaurants:
        result = {
            "id": restaurant.id,
            "name": restaurant.name,
            "city": restaurant.city,
            "cuisine": restaurant.cuisine,
            "rating": restaurant.rating,
            "is_open": restaurant.is_open,
            "price_band": restaurant.price_band,
        }
        if latitude is not None:
            result["distance_km"] = round(
                calculate_distance_km(
                    latitude, longitude, restaurant.lat, restaurant.lng
                ),
                2,
            )
            result["estimated_travel_minutes"] = estimate_delivery_eta(
                restaurant, latitude, longitude
            )
        results.append(result)
    return results


@app.get("/api/restaurants/{restaurant_id}/menu")
def api_get_menu(
    restaurant_id: str,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user)
):

    dishes = get_restaurant_menu(
        db=db,
        restaurant_id=restaurant_id,
        diet=user.diet,
        jain_only=(user.diet == "jain"),
        exclude_allergens=json.loads(
            user.allergens or "[]"
        )
    )

    if dishes is None:
        raise HTTPException(
            status_code=404,
            detail="Restaurant not found"
        )

    return [
        {
            "id": d.id,
            "restaurant_id": d.restaurant_id,
            "name": d.name,
            "veg_type": d.veg_type,
            "jain_friendly": d.jain_friendly,
            "spice_level": d.spice_level,
            "allergens": json.loads(d.allergens or "[]"),
            "price": d.price,
            "prep_minutes": d.prep_minutes,
            "rating": d.rating
        }
        for d in dishes
    ]

@app.post("/api/cart/items")
def api_add_cart_item(
    request: AddCartItemRequest,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user)
):
    item, error = add_item(
        db=db,
        user=user,
        dish_id=request.dish_id,
        quantity=request.quantity,
        budget_confirmation=request.budget_confirmation,
    )

    if error:
        status_code = 404 if error in {
            "Dish not found",
            "Restaurant not found"
        } else 400

        raise HTTPException(
            status_code=status_code,
            detail=error
        )

    return {
        "message": "Item added to cart successfully",
        "dish_id": item.dish_id,
        "quantity": item.quantity
    }


@app.get("/api/cart")
def api_view_cart(
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user)
):
    return get_cart_details(db, user)


@app.patch("/api/cart/items/{dish_id}")
def api_update_cart_item(
    dish_id: str,
    request: UpdateCartItemRequest,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user)
):
    success = update_item_quantity(
        db=db,
        user=user,
        dish_id=dish_id,
        quantity=request.quantity,
        budget_confirmation=request.budget_confirmation,
    )

    if not success:
        details = get_cart_details(db, user)
        current_item = next(
            (item for item in details["items"] if item["dish_id"] == dish_id),
            None,
        )
        dish = db.query(Dish).filter(Dish.id == dish_id).first()
        if (
            current_item
            and dish
            and not request.budget_confirmation
            and details["budget"] is not None
        ):
            projected = (
                details["subtotal"]
                - current_item["item_total"]
                + float(dish.price or 0) * request.quantity
            )
            if projected > details["budget"] and projected > details["subtotal"]:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Cart subtotal would be ₹{projected:.2f}, above your "
                        f"₹{details['budget']:.2f} budget. Confirm the over-budget change explicitly."
                    ),
                )
        raise HTTPException(
            status_code=400,
            detail="Cart item not found or dish is no longer allowed"
        )

    return {
        "message": "Cart quantity updated",
        "dish_id": dish_id,
        "quantity": request.quantity
    }


@app.delete("/api/cart/items/{dish_id}")
def api_remove_cart_item(
    dish_id: str,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user)
):
    success = remove_item(
        db=db,
        user=user,
        dish_id=dish_id
    )

    if not success:
        raise HTTPException(
            status_code=404,
            detail="Cart item not found"
        )

    return {
        "message": "Item removed from cart",
        "dish_id": dish_id
    }

@app.post("/api/orders/preview")
def api_preview_order(
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user)
):
    result, error = preview_order(db, user)

    if error:
        raise HTTPException(
            status_code=400,
            detail=error
        )

    return result


@app.post("/api/orders/place")
def api_place_order(
    request: PlaceOrderRequest,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user)
):
    result, error = place_order(
        db=db,
        user=user,
        confirmation_id=request.confirmation_id,
        additional_budget_confirmation=(
            request.additional_budget_confirmation
        ),
        user_confirmed=request.user_confirmed,
    )

    if error:
        raise HTTPException(
            status_code=400,
            detail=error
        )

    return result


@app.get("/api/orders/{order_id}")
def api_track_order(
    order_id: int,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user)
):
    result, error = track_order(
        db=db,
        user=user,
        order_id=order_id
    )

    if error:
        raise HTTPException(
            status_code=404,
            detail=error
        )

    return result


@app.post("/api/orders/{order_id}/advance")
def api_advance_order(
    order_id: int,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user)
):
    result, error = advance_order_status(
        db=db,
        user=user,
        order_id=order_id
    )

    if error:
        raise HTTPException(
            status_code=400,
            detail=error
        )

    return result


@app.post("/api/orders/{order_id}/cancel/preview")
def api_preview_cancel_order(
    order_id: int,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    result, error = preview_cancel_order(db, user, order_id)
    if error:
        raise HTTPException(status_code=400, detail=error)
    return result


@app.post("/api/orders/{order_id}/cancel")
def api_cancel_order(
    order_id: int,
    request: CancelOrderRequest | None = None,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user)
):
    result, error = cancel_order(
        db=db,
        user=user,
        order_id=order_id,
        confirmation_id=request.confirmation_id if request else None,
    )

    if error:
        raise HTTPException(
            status_code=400,
            detail=error
        )

    return result


FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
if FRONTEND_DIR.is_dir():
    app.mount("/app", StaticFiles(directory=FRONTEND_DIR, html=True), name="web-app")

# The official MCP SDK app owns the exact Streamable HTTP route `/mcp`.
# It is mounted last so all existing FastAPI routes and the frontend keep
# their current routing and behavior.
app.mount("/", mcp_asgi_app, name="mcp-streamable-http")

