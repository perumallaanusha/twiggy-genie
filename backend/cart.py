
import json
import math

from sqlalchemy.orm import Session

from backend.models import Cart, CartItem, Dish, Restaurant, User


def get_or_create_cart(db: Session, user: User):
    cart = db.query(Cart).filter(
        Cart.user_id == user.id
    ).first()

    if not cart:
        cart = Cart(user_id=user.id)
        db.add(cart)
        db.flush()

    return cart


def get_cart_subtotal(db: Session, user: User) -> float:
    """Calculate the current cart subtotal without creating a cart row."""
    cart = db.query(Cart).filter(Cart.user_id == user.id).first()
    if not cart:
        return 0.0

    rows = (
        db.query(CartItem.quantity, Dish.price)
        .join(Dish, Dish.id == CartItem.dish_id)
        .filter(CartItem.cart_id == cart.id)
        .all()
    )
    if any(
        price is None
        or not math.isfinite(float(price))
        or quantity < 1
        for quantity, price in rows
    ):
        return math.inf
    return round(sum(float(price or 0) * quantity for quantity, price in rows), 2)


def validate_dish_for_user(
    dish: Dish,
    restaurant: Restaurant,
    user: User
):
    """Enforce dietary, allergen and restaurant restrictions."""

    if restaurant is None:
        return False, "Restaurant not found"

    if not restaurant.is_open:
        return False, "Restaurant is currently closed"

    try:
        price = float(dish.price)
        budget = float(user.budget)
    except (TypeError, ValueError):
        return False, "Unable to verify dish price or user budget"
    if not math.isfinite(price) or price < 0:
        return False, "Dish has an invalid price"
    if not math.isfinite(budget) or budget <= 0:
        return False, "A valid user budget is required"

    # Diet validation
    if user.diet == "veg":
        allowed_types = {"veg"}

    elif user.diet == "jain":
        allowed_types = {"veg"}

        if not dish.jain_friendly:
            return False, "Dish is not Jain-friendly"

    elif user.diet == "eggetarian":
        allowed_types = {"veg", "egg"}

    elif user.diet == "nonveg":
        allowed_types = {"veg", "egg", "nonveg"}

    else:
        return False, "Unsupported dietary preference"

    if dish.veg_type not in allowed_types:
        return False, "Dish does not match your dietary preference"

    # Allergen validation
    try:
        dish_allergens = json.loads(dish.allergens or "[]")
        user_allergens = json.loads(user.allergens or "[]")
    except (ValueError, TypeError):
        return False, "Unable to verify allergen information"

    if not isinstance(dish_allergens, list):
        return False, "Invalid dish allergen information"

    if not isinstance(user_allergens, list):
        return False, "Invalid user allergen information"

    dish_allergens = {
        str(a).strip().casefold()
        for a in dish_allergens
    }

    user_allergens = {
        str(a).strip().casefold()
        for a in user_allergens
    }

    conflicts = dish_allergens.intersection(user_allergens)

    if conflicts:
        return False, (
            "Dish contains your restricted allergen(s): "
            + ", ".join(sorted(conflicts))
        )

    return True, "Dish is allowed"


def add_item(
    db: Session,
    user: User,
    dish_id: str,
    quantity: int,
    budget_confirmation: bool = False,
):
    if not isinstance(quantity, int) or quantity < 1 or quantity > 20:
        return None, "Quantity must be between 1 and 20"

    dish = db.query(Dish).filter(
        Dish.id == dish_id
    ).first()

    if not dish:
        return None, "Dish not found"

    restaurant = db.query(Restaurant).filter(
        Restaurant.id == dish.restaurant_id
    ).first()

    if not restaurant:
        return None, "Restaurant not found"

    allowed, message = validate_dish_for_user(
        dish,
        restaurant,
        user
    )

    if not allowed:
        return None, message

    if user.budget is None or float(user.budget) <= 0:
        return None, "A valid user budget is required"

    projected_subtotal = get_cart_subtotal(db, user) + float(dish.price or 0) * quantity
    if not math.isfinite(projected_subtotal):
        return None, "Unable to verify the current cart subtotal"
    if projected_subtotal > float(user.budget) and not budget_confirmation:
        return None, (
            f"Cart subtotal would be ₹{projected_subtotal:.2f}, above your "
            f"₹{float(user.budget):.2f} budget. Confirm the over-budget change explicitly."
        )

    cart = get_or_create_cart(db, user)

    cart_item = db.query(CartItem).filter(
        CartItem.cart_id == cart.id,
        CartItem.dish_id == dish.id
    ).first()

    if cart_item:
        cart_item.quantity += quantity
    else:
        cart_item = CartItem(
            cart_id=cart.id,
            dish_id=dish.id,
            quantity=quantity
        )
        db.add(cart_item)

    db.commit()
    db.refresh(cart_item)

    return cart_item, None


def get_cart_details(db: Session, user: User):
    cart = get_or_create_cart(db, user)

    items = db.query(CartItem).filter(
        CartItem.cart_id == cart.id
    ).all()

    result = []
    subtotal = 0.0

    for item in items:
        dish = db.query(Dish).filter(
            Dish.id == item.dish_id
        ).first()

        if not dish:
            continue

        restaurant = db.query(Restaurant).filter(
            Restaurant.id == dish.restaurant_id
        ).first()
        allowed, validation_message = validate_dish_for_user(
            dish, restaurant, user
        )

        item_total = float(dish.price or 0) * item.quantity
        subtotal += item_total

        result.append({
            "dish_id": dish.id,
            "name": dish.name,
            "quantity": item.quantity,
            "unit_price": float(dish.price or 0),
            "item_total": round(item_total, 2),
            "is_allowed": allowed,
            "validation_message": None if allowed else validation_message,
        })

    budget = float(user.budget) if user.budget is not None else None
    return {
        "cart_id": cart.id,
        "user_id": user.id,
        "items": result,
        "item_count": sum(
            item["quantity"] for item in result
        ),
        "subtotal": round(subtotal, 2),
        "budget": budget,
        "over_budget": budget is not None and subtotal > budget,
        "remaining_budget": (
            round(budget - subtotal, 2) if budget is not None else None
        ),
    }


def update_item_quantity(
    db: Session,
    user: User,
    dish_id: str,
    quantity: int,
    budget_confirmation: bool = False,
):
    if not isinstance(quantity, int) or quantity < 1 or quantity > 20:
        return False

    cart = get_or_create_cart(db, user)

    item = db.query(CartItem).filter(
        CartItem.cart_id == cart.id,
        CartItem.dish_id == dish_id
    ).first()

    if not item:
        return False

    dish = db.query(Dish).filter(
        Dish.id == dish_id
    ).first()

    if not dish:
        return False

    restaurant = db.query(Restaurant).filter(
        Restaurant.id == dish.restaurant_id
    ).first()

    if not restaurant:
        return False

    allowed, _ = validate_dish_for_user(
        dish,
        restaurant,
        user
    )

    if not allowed:
        return False

    current_subtotal = get_cart_subtotal(db, user)
    projected_subtotal = current_subtotal - (float(dish.price or 0) * item.quantity) + (
        float(dish.price or 0) * quantity
    )
    if (
        not math.isfinite(projected_subtotal)
        or
        user.budget is None
        or float(user.budget) <= 0
        or (
            projected_subtotal > float(user.budget)
            and projected_subtotal > current_subtotal
            and not budget_confirmation
        )
    ):
        return False

    item.quantity = quantity

    db.commit()

    return True


def remove_item(
    db: Session,
    user: User,
    dish_id: str
):
    cart = get_or_create_cart(db, user)

    item = db.query(CartItem).filter(
        CartItem.cart_id == cart.id,
        CartItem.dish_id == dish_id
    ).first()

    if not item:
        return False

    db.delete(item)
    db.commit()

    return True
