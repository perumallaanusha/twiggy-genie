
import json
import math

from sqlalchemy.orm import Session

from backend.models import Restaurant, Dish


def calculate_distance_km(lat1, lon1, lat2, lon2):
    """Calculate distance using the Haversine formula."""

    radius = 6371

    lat1, lon1, lat2, lon2 = map(
        math.radians,
        [lat1, lon1, lat2, lon2]
    )

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1)
        * math.cos(lat2)
        * math.sin(dlon / 2) ** 2
    )

    return radius * 2 * math.atan2(
        math.sqrt(a),
        math.sqrt(1 - a)
    )


def estimate_delivery_eta(
    restaurant,
    user_lat=None,
    user_lng=None
):
    """
    Estimate delivery time.

    Travel speed is an initial configurable assumption
    of 20 km/h.
    """

    travel_minutes = 0

    if (
        user_lat is not None
        and user_lng is not None
        and restaurant.lat is not None
        and restaurant.lng is not None
    ):
        distance = calculate_distance_km(
            restaurant.lat,
            restaurant.lng,
            user_lat,
            user_lng
        )

        travel_minutes = math.ceil(
            (distance / 20) * 60
        )

    return travel_minutes


def search_restaurants(
    db: Session,
    city=None,
    cuisine=None,
    min_rating=None,
    max_price_band=None,
    only_open=True,
    user_lat=None,
    user_lng=None,
    radius_km=None,
):

    if (user_lat is None) != (user_lng is None):
        raise ValueError("Both latitude and longitude are required")
    if radius_km is not None and user_lat is None:
        raise ValueError("Coordinates are required when setting a radius")
    if user_lat is not None and not -90 <= user_lat <= 90:
        raise ValueError("Latitude must be between -90 and 90")
    if user_lng is not None and not -180 <= user_lng <= 180:
        raise ValueError("Longitude must be between -180 and 180")
    if radius_km is not None and radius_km <= 0:
        raise ValueError("Radius must be greater than zero")

    query = db.query(Restaurant)

    if city:
        query = query.filter(
            Restaurant.city.ilike(city)
        )

    if cuisine:
        query = query.filter(
            Restaurant.cuisine.ilike(f"%{cuisine}%")
        )

    if min_rating is not None:
        query = query.filter(
            Restaurant.rating >= min_rating
        )

    if max_price_band is not None:
        query = query.filter(
            Restaurant.price_band <= max_price_band
        )

    if only_open:
        query = query.filter(
            Restaurant.is_open.is_(True)
        )

    restaurants = query.all()

    if user_lat is not None:
        located = []
        for restaurant in restaurants:
            if restaurant.lat is None or restaurant.lng is None:
                continue
            distance = calculate_distance_km(
                user_lat, user_lng, restaurant.lat, restaurant.lng
            )
            if radius_km is None or distance <= radius_km:
                located.append((distance, restaurant))
        located.sort(key=lambda item: (item[0], -(item[1].rating or 0)))
        return [restaurant for _, restaurant in located]

    restaurants.sort(key=lambda restaurant: -(restaurant.rating or 0))

    return restaurants


def get_restaurant_menu(
    db: Session,
    restaurant_id: str,
    diet=None,
    jain_only=False,
    max_price=None,
    max_spice=None,
    exclude_allergens=None
):

    restaurant = db.query(Restaurant).filter(
        Restaurant.id == restaurant_id
    ).first()

    if not restaurant:
        return None

    query = db.query(Dish).filter(
        Dish.restaurant_id == restaurant_id
    )

    if diet == "veg":
        query = query.filter(
            Dish.veg_type == "veg"
        )

    elif diet == "eggetarian":
        query = query.filter(
            Dish.veg_type.in_(["veg", "egg"])
        )

    elif diet == "nonveg":
        query = query.filter(
            Dish.veg_type.in_(["veg", "egg", "nonveg"])
        )

    elif diet == "jain" or jain_only:
        query = query.filter(
            Dish.veg_type == "veg",
            Dish.jain_friendly.is_(True)
        )
    elif diet is not None and diet not in {"veg", "jain", "eggetarian", "nonveg"}:
        return []

    if max_price is not None:
        query = query.filter(
            Dish.price <= max_price
        )

    if max_spice is not None:
        query = query.filter(
            Dish.spice_level <= max_spice
        )

    dishes = query.all()

    excluded = {
        allergen.strip().lower()
        for allergen in (exclude_allergens or [])
    }

    result = []

    for dish in dishes:

        try:
            allergens = json.loads(dish.allergens or "[]")
        except (TypeError, ValueError):
            # Invalid allergen metadata must never be treated as allergen-free.
            continue
        if not isinstance(allergens, list):
            continue

        normalized_allergens = {
            str(a).strip().casefold() for a in allergens
        }

        if normalized_allergens & excluded:
            continue

        result.append(dish)

    return result
