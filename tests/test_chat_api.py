"""HTTP-level integration checks run against a separate in-memory database."""

import os
import subprocess
import sys
import textwrap
import unittest


class ChatApiIntegration(unittest.TestCase):
    def test_authenticated_chat_and_location_flow(self):
        script = textwrap.dedent(
            """
            import json
            import os
            from fastapi.testclient import TestClient
            from sqlalchemy import create_engine
            from sqlalchemy.orm import sessionmaker
            from sqlalchemy.pool import StaticPool

            from backend.agent import (
                AgentInferenceError,
                AgentProviderUnavailable,
                IntentAnalysis,
                build_agent,
            )
            from backend.auth import hash_token
            from backend.database import Base, get_db
            from backend.main import app, get_agent_graph
            from backend.models import Cart, Dish, Order, Restaurant, User

            engine = create_engine(
                'sqlite://', connect_args={'check_same_thread': False}, poolclass=StaticPool
            )
            Base.metadata.create_all(engine)
            Session = sessionmaker(bind=engine, expire_on_commit=False)
            db = Session()
            user = User(
                diet='veg', allergens=json.dumps(['peanut']), city='Bengaluru', budget=300,
                token_hash=hash_token('integration-token'),
            )
            restaurant = Restaurant(
                id='R_HTTP', name='HTTP Kitchen', city='Bengaluru', cuisine='Indian',
                rating=4.5, is_open=True, price_band=2, lat=12.97, lng=77.59,
            )
            db.add_all([user, restaurant])
            db.flush()
            db.add(Cart(user_id=user.id))
            db.add(Dish(
                id='D_HTTP', restaurant_id=restaurant.id, name='Veg Thali',
                veg_type='veg', jain_friendly=True, spice_level=1, allergens='[]',
                price=180, prep_minutes=15, rating=4.7,
            ))
            db.add(Dish(
                id='D_HTTP_PEANUT', restaurant_id=restaurant.id,
                name='Peanut Thali', veg_type='veg', jain_friendly=True,
                spice_level=1, allergens='["peanut"]',
                price=50, prep_minutes=10, rating=4.0,
            ))
            db.commit()

            def get_test_db():
                yield db

            def classifier(message, user, pending_action=None):
                if message == 'provider unavailable':
                    raise AgentProviderUnavailable('provider rejected response format')
                if message == 'inference failed':
                    raise AgentInferenceError('classification failed safely')
                if 'yes' in message.casefold():
                    return IntentAnalysis(confirmed=True)
                if 'near' in message.casefold():
                    return IntentAnalysis(intent='restaurant_search')
                return IntentAnalysis(intent='recommendation', dish_query='thali')

            app.dependency_overrides[get_db] = get_test_db
            app.dependency_overrides[get_agent_graph] = lambda: build_agent(classifier)
            headers = {'Authorization': 'Bearer integration-token'}
            with TestClient(app) as client:
                response = client.post(
                    '/api/chat', headers=headers,
                    json={
                        'message': 'find something near me',
                        'session_id': 'integration-session',
                        'latitude': 12.97, 'longitude': 77.59, 'radius_km': 3,
                    },
                )
                assert response.status_code == 200, response.text
                data = response.json()
                assert data['session_id'] == 'integration-session'
                assert data['results'][0]['id'] == 'R_HTTP'
                assert 'distance_km' in data['results'][0]
                provider_error = client.post(
                    '/api/chat', headers=headers,
                    json={'message': 'provider unavailable', 'session_id': 'provider-error'},
                )
                assert provider_error.status_code == 503, provider_error.text
                assert 'provider rejected response format' in provider_error.json()['detail']
                inference_error = client.post(
                    '/api/chat', headers=headers,
                    json={'message': 'inference failed', 'session_id': 'inference-error'},
                )
                assert inference_error.status_code == 502, inference_error.text
                assert inference_error.json()['detail'] == 'classification failed safely'
                menu = client.get(
                    '/api/restaurants/R_HTTP/menu', headers=headers
                )
                assert menu.status_code == 200
                assert 'D_HTTP_PEANUT' not in {item['id'] for item in menu.json()}

                frontend = client.get('/app/')
                assert frontend.status_code == 200, frontend.text
                assert 'Twiggy Genie' in frontend.text
                stylesheet = client.get('/app/styles.css')
                assert stylesheet.status_code == 200
                assert '.app-shell' in stylesheet.text

                missing_auth = client.post('/api/chat', json={'message': 'hello'})
                assert missing_auth.status_code in (401, 403), missing_auth.text
                preflight = client.options(
                    '/api/chat',
                    headers={
                        'Origin': 'http://localhost:5173',
                        'Access-Control-Request-Method': 'POST',
                        'Access-Control-Request-Headers': 'authorization,content-type',
                    },
                )
                assert preflight.status_code == 200, preflight.text
                assert preflight.headers.get('access-control-allow-origin') == 'http://localhost:5173'

                invalid_location = client.post(
                    '/api/chat', headers=headers,
                    json={'message': 'near me', 'latitude': 12.97},
                )
                assert invalid_location.status_code == 422, invalid_location.text

                over_budget = client.post(
                    '/api/cart/items', headers=headers,
                    json={'dish_id': 'D_HTTP', 'quantity': 2},
                )
                assert over_budget.status_code == 400, over_budget.text
                assert client.get('/api/cart', headers=headers).json()['item_count'] == 0
                allergen_bypass = client.post(
                    '/api/cart/items', headers=headers,
                    json={
                        'dish_id': 'D_HTTP_PEANUT', 'quantity': 1,
                        'budget_confirmation': True,
                    },
                )
                assert allergen_bypass.status_code == 400, allergen_bypass.text
                allowed_over_budget = client.post(
                    '/api/cart/items', headers=headers,
                    json={
                        'dish_id': 'D_HTTP', 'quantity': 2,
                        'budget_confirmation': True,
                    },
                )
                assert allowed_over_budget.status_code == 200, allowed_over_budget.text
                cart_state = client.get('/api/cart', headers=headers).json()
                assert cart_state['budget'] == 300
                assert cart_state['over_budget'] is True
                denied_quantity_update = client.patch(
                    '/api/cart/items/D_HTTP', headers=headers,
                    json={'quantity': 3},
                )
                assert denied_quantity_update.status_code == 400
                assert 'above your' in denied_quantity_update.json()['detail']
                confirmed_quantity_update = client.patch(
                    '/api/cart/items/D_HTTP', headers=headers,
                    json={'quantity': 3, 'budget_confirmation': True},
                )
                assert confirmed_quantity_update.status_code == 200

                order_preview = client.post('/api/orders/preview', headers=headers)
                assert order_preview.status_code == 200, order_preview.text
                preview_data = order_preview.json()
                assert preview_data['budget_confirmation_required'] is True
                missing_budget_confirmation = client.post(
                    '/api/orders/place', headers=headers,
                    json={'confirmation_id': preview_data['confirmation_id']},
                )
                assert missing_budget_confirmation.status_code == 400
                missing_budget_override = client.post(
                    '/api/orders/place', headers=headers,
                    json={
                        'confirmation_id': preview_data['confirmation_id'],
                        'user_confirmed': True,
                    },
                )
                assert missing_budget_override.status_code == 400
                order_placed = client.post(
                    '/api/orders/place', headers=headers,
                    json={
                        'confirmation_id': preview_data['confirmation_id'],
                        'user_confirmed': True,
                        'additional_budget_confirmation': True,
                    },
                )
                assert order_placed.status_code == 200, order_placed.text

                cancellable = Order(
                    user_id=user.id, status='PLACED', total_amount=100
                )
                db.add(cancellable)
                db.commit()
                direct_cancel = client.post(
                    f'/api/orders/{cancellable.id}/cancel', headers=headers
                )
                assert direct_cancel.status_code == 400, direct_cancel.text
                cancel_preview = client.post(
                    f'/api/orders/{cancellable.id}/cancel/preview', headers=headers
                )
                assert cancel_preview.status_code == 200, cancel_preview.text
                cancel_id = cancel_preview.json()['confirmation_id']
                cancelled = client.post(
                    f'/api/orders/{cancellable.id}/cancel', headers=headers,
                    json={'confirmation_id': cancel_id},
                )
                assert cancelled.status_code == 200, cancelled.text
                replay_cancel = client.post(
                    f'/api/orders/{cancellable.id}/cancel', headers=headers,
                    json={'confirmation_id': cancel_id},
                )
                assert replay_cancel.status_code == 400

                app.dependency_overrides.pop(get_agent_graph)
                os.environ['TWIGGY_LLM_PROVIDER'] = 'openai'
                unconfigured = client.post(
                    '/api/chat', headers=headers,
                    json={'message': 'recommend dinner'},
                )
                assert unconfigured.status_code == 503, unconfigured.text

            db.close()
            engine.dispose()
            print('chat-api-integration-ok')
            """
        )
        environment = os.environ.copy()
        environment["TWIGGY_DATABASE_URL"] = "sqlite://"
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=os.getcwd(),
            env=environment,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("chat-api-integration-ok", result.stdout)


if __name__ == "__main__":
    unittest.main()
