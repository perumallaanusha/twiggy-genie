
import json
import secrets
from datetime import datetime, timedelta

from sqlalchemy.orm import Session

from backend.models import (
    Cart,
    CartItem,
    Dish,
    Restaurant,
    Order,
    OrderItem,
    OrderConfirmation,
    CancellationConfirmation,
    User
)

from backend.cart import validate_dish_for_user


ORDER_STATUSES = [
    "PLACED",
    "ACCEPTED",
    "PREPARING",
    "OUT_FOR_DELIVERY",
    "DELIVERED"
]


def get_user_cart(db: Session, user: User):
    return db.query(Cart).filter(
        Cart.user_id == user.id
    ).first()


def build_cart_snapshot(db: Session, user: User):
    cart = get_user_cart(db, user)

    if not cart:
        return None, "Cart is empty"

    cart_items = db.query(CartItem).filter(
        CartItem.cart_id == cart.id
    ).all()

    if not cart_items:
        return None, "Cart is empty"

    snapshot = []
    subtotal = 0.0

    for item in cart_items:
        if not isinstance(item.quantity, int) or not 1 <= item.quantity <= 20:
            return None, "Cart contains an invalid quantity"

        dish = db.query(Dish).filter(
            Dish.id == item.dish_id
        ).first()

        if not dish:
            return None, "Dish no longer exists"

        restaurant = db.query(Restaurant).filter(
            Restaurant.id == dish.restaurant_id
        ).first()

        if not restaurant:
            return None, "Restaurant not found"

        allowed, message = validate_dish_for_user(
            dish, restaurant, user
        )

        if not allowed:
            return None, message

        item_total = round(dish.price * item.quantity, 2)
        subtotal += item_total

        snapshot.append({
            "dish_id": dish.id,
            "restaurant_id": restaurant.id,
            "name": dish.name,
            "quantity": item.quantity,
            "unit_price": dish.price,
            "item_total": item_total
        })

    return {
        "cart_id": cart.id,
        "items": snapshot,
        "subtotal": round(subtotal, 2)
    }, None


def preview_order(db: Session, user: User):
    snapshot, error = build_cart_snapshot(db, user)

    if error:
        return None, error

    confirmation_id = secrets.token_urlsafe(32)

    confirmation = OrderConfirmation(
        confirmation_id=confirmation_id,
        user_id=user.id,
        cart_snapshot=json.dumps(snapshot),
        expires_at=datetime.utcnow() + timedelta(minutes=10),
        used=False
    )

    db.add(confirmation)
    db.commit()

    return {
        "message": "Order preview created",
        "confirmation_id": confirmation_id,
        "expires_in_minutes": 10,
        "items": snapshot["items"],
        "subtotal": snapshot["subtotal"],
        "requires_user_confirmation": True,
        "budget_confirmation_required": (
            snapshot["subtotal"] > float(user.budget)
            or snapshot["subtotal"] > 2000
        ),
        "next_step": (
            "Ask the user to confirm before placing the order"
        )
    }, None


def place_order(
    db: Session,
    user: User,
    confirmation_id: str,
    additional_budget_confirmation: bool = False,
    user_confirmed: bool = False,
):
    if not user_confirmed:
        return None, "Explicit user confirmation is required before placing the order"

    confirmation = db.query(OrderConfirmation).filter(
        OrderConfirmation.confirmation_id == confirmation_id,
        OrderConfirmation.user_id == user.id
    ).with_for_update().first()

    if not confirmation:
        return None, "Invalid confirmation ID"

    if confirmation.used:
        return None, "Confirmation ID has already been used"

    if confirmation.expires_at <= datetime.utcnow():
        return None, "Confirmation ID has expired"

    try:
        saved_snapshot = json.loads(
            confirmation.cart_snapshot
        )
    except (ValueError, TypeError):
        return None, "Invalid order confirmation data"

    current_snapshot, error = build_cart_snapshot(
        db, user
    )

    if error:
        return None, error

    if saved_snapshot != current_snapshot:
        return None, (
            "Cart has changed. Please preview the order again."
        )

    total = current_snapshot["subtotal"]
    if total > float(user.budget) and not additional_budget_confirmation:
        return None, (
            f"Order exceeds your ₹{user.budget:.2f} budget. "
            "Explicit budget confirmation is required."
        )

    if total > 2000 and not additional_budget_confirmation:
        return None, (
            "Order exceeds Rs. 2000. "
            "Explicit additional user confirmation is required."
        )

    consumed = db.query(OrderConfirmation).filter(
        OrderConfirmation.id == confirmation.id,
        OrderConfirmation.used.is_(False),
    ).update(
        {OrderConfirmation.used: True},
        synchronize_session=False,
    )
    if consumed != 1:
        return None, "Confirmation ID has already been used"
    
    order = Order(
        user_id=user.id,
        status="PLACED",
        total_amount=total
    )

    db.add(order)
    db.flush()

    for item in current_snapshot["items"]:
        order_item = OrderItem(
            order_id=order.id,
            dish_id=item["dish_id"],
            quantity=item["quantity"],
            unit_price=item["unit_price"]
        )
        db.add(order_item)

    # Clear the user's cart after successful order creation.
    cart = get_user_cart(db, user)

    if cart:
        db.query(CartItem).filter(
            CartItem.cart_id == cart.id
        ).delete(synchronize_session=False)

    db.commit()
    db.refresh(order)

    return {
        "message": "Order placed successfully",
        "order_id": order.id,
        "status": order.status,
        "total_amount": order.total_amount,
        "created_at": order.created_at.isoformat()
    }, None


def track_order(
    db: Session,
    user: User,
    order_id: int
):
    order = db.query(Order).filter(
        Order.id == order_id,
        Order.user_id == user.id
    ).first()

    if not order:
        return None, "Order not found"

    order_items = db.query(OrderItem, Dish, Restaurant).outerjoin(
        Dish, OrderItem.dish_id == Dish.id
    ).outerjoin(
        Restaurant, Dish.restaurant_id == Restaurant.id
    ).filter(
        OrderItem.order_id == order.id
    ).order_by(OrderItem.id).all()
    items = [
        {
            "dish_id": item.dish_id,
            "name": dish.name if dish else None,
            "restaurant_name": restaurant.name if restaurant else None,
            "quantity": item.quantity,
            "unit_price": item.unit_price,
            "item_total": round(float(item.unit_price) * item.quantity, 2),
        }
        for item, dish, restaurant in order_items
    ]

    return {
        "order_id": order.id,
        "status": order.status,
        "total_amount": order.total_amount,
        "created_at": order.created_at.isoformat(),
        "items": items,
        "delivery_eta": None,
    }, None


def advance_order_status(
    db: Session,
    user: User,
    order_id: int
):
    order = db.query(Order).filter(
        Order.id == order_id,
        Order.user_id == user.id
    ).first()

    if not order:
        return None, "Order not found"

    if order.status == "CANCELLED":
        return None, "Cancelled order cannot be advanced"

    try:
        current_index = ORDER_STATUSES.index(order.status)
    except ValueError:
        return None, "Invalid order status"

    if current_index == len(ORDER_STATUSES) - 1:
        return {
            "order_id": order.id,
            "status": order.status,
            "message": "Order already delivered"
        }, None

    order.status = ORDER_STATUSES[current_index + 1]

    db.commit()

    return {
        "order_id": order.id,
        "status": order.status,
        "message": "Order status updated"
    }, None


def preview_cancel_order(
    db: Session,
    user: User,
    order_id: int
):
    order = db.query(Order).filter(
        Order.id == order_id,
        Order.user_id == user.id
    ).first()

    if not order:
        return None, "Order not found"

    if order.status not in {"PLACED", "ACCEPTED"}:
        return None, (
            "Order cannot be cancelled at this stage"
        )

    confirmation_id = secrets.token_urlsafe(32)
    confirmation = CancellationConfirmation(
        confirmation_id=confirmation_id,
        user_id=user.id,
        order_id=order.id,
        expected_status=order.status,
        expires_at=datetime.utcnow() + timedelta(minutes=10),
        used=False,
    )
    db.add(confirmation)
    db.commit()

    return {
        "message": "Cancellation confirmation created",
        "confirmation_id": confirmation_id,
        "order_id": order.id,
        "status": order.status,
        "expires_in_minutes": 10,
        "requires_user_confirmation": True,
        "next_step": "Ask the user to explicitly confirm cancellation",
    }, None


def cancel_order(
    db: Session,
    user: User,
    order_id: int,
    confirmation_id: str | None = None,
):
    if not confirmation_id:
        return None, "Explicit cancellation confirmation is required"

    confirmation = db.query(CancellationConfirmation).filter(
        CancellationConfirmation.confirmation_id == confirmation_id,
        CancellationConfirmation.user_id == user.id,
        CancellationConfirmation.order_id == order_id,
    ).with_for_update().first()

    if not confirmation:
        return None, "Invalid cancellation confirmation ID"
    if confirmation.used:
        return None, "Cancellation confirmation ID has already been used"
    if confirmation.expires_at <= datetime.utcnow():
        return None, "Cancellation confirmation ID has expired"

    order = db.query(Order).filter(
        Order.id == order_id,
        Order.user_id == user.id
    ).with_for_update().first()

    if not order:
        return None, "Order not found"
    if order.status != confirmation.expected_status:
        return None, "Order status changed. Request cancellation confirmation again."

    if order.status not in {"PLACED", "ACCEPTED"}:
        return None, (
            "Order cannot be cancelled at this stage"
        )

    consumed = db.query(CancellationConfirmation).filter(
        CancellationConfirmation.id == confirmation.id,
        CancellationConfirmation.used.is_(False),
    ).update(
        {CancellationConfirmation.used: True},
        synchronize_session=False,
    )
    if consumed != 1:
        return None, "Cancellation confirmation ID has already been used"

    order.status = "CANCELLED"

    db.commit()

    return {
        "message": "Order cancelled successfully",
        "order_id": order.id,
        "status": order.status
    }, None
