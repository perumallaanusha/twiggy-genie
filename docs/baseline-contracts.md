# Baseline contracts

This file records the original backend contracts and the final safety checks.
Tests use an in-memory SQLite database and do not initialize or modify
`twiggy_genie.db`.

## Existing API surface

- `GET /`, `GET /health`
- `POST /api/eval/token`, `POST /api/auth/signup`, `POST /api/auth/login`,
  `GET /api/auth/me`
- `GET /api/restaurants`, `GET /api/restaurants/{restaurant_id}/menu`
- `POST /api/cart/items`, `GET /api/cart`, `PATCH /api/cart/items/{dish_id}`,
  `DELETE /api/cart/items/{dish_id}`
- `POST /api/orders/preview`, `POST /api/orders/place`,
  `GET /api/orders/{order_id}`, `POST /api/orders/{order_id}/advance`,
  `POST /api/orders/{order_id}/cancel/preview`,
  `POST /api/orders/{order_id}/cancel`
- `POST /api/chat`

The function-level tests cover the existing search, menu, cart, authentication,
order preview/placement/tracking/cancellation contracts. All current order
placement calls require a preview confirmation ID, and that ID is single use.

## Safety contracts

- The original cart functions did not enforce `User.budget`; the final
  implementation checks cart add/update and order placement against the
  signed-in user's budget.
- Over-budget cart add/update requests need `budget_confirmation: true`.
  Order placement needs both `user_confirmed: true` and
  `additional_budget_confirmation: true` when the total exceeds the profile
  budget or the existing Rs. 2,000 threshold.
- Cancellation checks eligibility (only `PLACED` and `ACCEPTED` orders) and
  requires a short-lived, user/order-scoped, single-use confirmation token.
  The agent only consumes the token after an exact affirmative reply.
- Menu results fail closed on an unsupported diet or malformed allergen data.
  Cart reads flag any item that no longer passes current user restrictions;
  order preview revalidates every cart item.
- Restaurant and menu descriptions are not passed to the language model.
  Confirmation is checked against the user's exact reply in Python, not the
  model's classification output.
- Restaurant search accepts optional latitude, longitude, and radius filters.
  It sorts nearby results by distance and returns distance and estimated travel
  minutes through the API and conversational agent.
- The suite uses Python's built-in `unittest`; its HTTP integration check runs
  against an isolated in-memory SQLite database.

## Run

From the project root:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
