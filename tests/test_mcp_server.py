"""End-to-end Streamable HTTP tests using the official MCP Python client."""

import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path


class MCPServerIntegration(unittest.TestCase):
    def test_streamable_http_auth_tools_and_confirmation_flows(self):
        worker = textwrap.dedent(
            r'''
            import asyncio
            import json
            import socket

            import httpx
            import uvicorn
            from mcp import ClientSession
            from mcp.client.streamable_http import streamablehttp_client

            from backend.auth import hash_token
            from backend.database import Base, SessionLocal, engine
            from backend.main import app
            from backend.models import Cart, Dish, Order, Restaurant, User
            from mcp_server.server import mcp

            Base.metadata.create_all(engine)
            db = SessionLocal()
            primary = User(
                diet='veg', allergens='["peanut"]', city='Bengaluru', budget=500,
                token_hash=hash_token('mcp-primary-token'),
            )
            secondary = User(
                diet='veg', allergens='[]', city='Mumbai', budget=700,
                token_hash=hash_token('mcp-secondary-token'),
            )
            restaurant = Restaurant(
                id='R_MCP', name='MCP Kitchen', city='Bengaluru', cuisine='Indian',
                description='Fixture restaurant', lat=12.97, lng=77.59,
                rating=4.5, is_open=True, price_band=2,
            )
            db.add_all([primary, secondary, restaurant])
            db.flush()
            db.add_all([
                Cart(user_id=primary.id), Cart(user_id=secondary.id),
                Dish(
                    id='D_MCP_SAFE', restaurant_id=restaurant.id, name='Veg Thali',
                    veg_type='veg', jain_friendly=True, spice_level=2,
                    allergens='[]', price=180, prep_minutes=20, rating=4.5,
                ),
                Dish(
                    id='D_MCP_PEANUT', restaurant_id=restaurant.id, name='Peanut Rice',
                    veg_type='veg', jain_friendly=True, spice_level=1,
                    allergens='["peanut"]', price=80, prep_minutes=10, rating=4.0,
                ),
            ])
            db.commit()
            db.close()

            sock = socket.socket()
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
            config = uvicorn.Config(app, log_level='error', lifespan='on')
            server = uvicorn.Server(config)

            async def wait_for_server():
                task = asyncio.create_task(server.serve(sockets=[sock]))
                async with httpx.AsyncClient() as probe:
                    for _ in range(100):
                        if task.done():
                            await task
                        try:
                            response = await probe.get(f'http://127.0.0.1:{port}/health')
                            if response.status_code == 200:
                                return task
                        except httpx.HTTPError:
                            pass
                        await asyncio.sleep(0.05)
                raise AssertionError('ASGI app did not start')

            async def run_client(token):
                async with streamablehttp_client(
                    f'http://127.0.0.1:{port}/mcp',
                    headers={'Authorization': f'Bearer {token}'},
                ) as (read_stream, write_stream, _):
                    async with ClientSession(read_stream, write_stream) as session:
                        await session.initialize()
                        return session

            async def main():
                task = await wait_for_server()
                try:
                    async with streamablehttp_client(
                        f'http://127.0.0.1:{port}/mcp',
                        headers={'Authorization': 'Bearer mcp-primary-token'},
                    ) as (read_stream, write_stream, _):
                        async with ClientSession(read_stream, write_stream) as client:
                            await client.initialize()
                            listing = await client.list_tools()
                            names = {tool.name for tool in listing.tools}
                            expected = {
                                'search_restaurants', 'get_menu', 'add_to_cart',
                                'view_cart', 'preview_order', 'place_order',
                                'track_order', 'cancel_order',
                            }
                            assert names == expected, names
                            for tool in listing.tools:
                                assert tool.inputSchema.get('type') == 'object', tool.name
                                assert tool.outputSchema.get('type') == 'object', tool.name
                                assert tool.outputSchema.get('properties'), tool.name
                            schemas = {tool.name: tool.inputSchema for tool in listing.tools}
                            assert 'city' in schemas['search_restaurants']['properties']
                            assert 'restaurant_id' in schemas['get_menu']['properties']
                            assert {'dish_id', 'quantity'} <= set(
                                schemas['add_to_cart']['properties']
                            )
                            assert 'confirmation_id' in schemas['place_order']['properties']
                            assert 'order_id' in schemas['track_order']['properties']
                            assert 'confirmation_id' in schemas['cancel_order']['properties']

                            found = await client.call_tool(
                                'search_restaurants', {'city': 'Bengaluru'}
                            )
                            assert not found.isError, found
                            assert any(
                                row['id'] == 'R_MCP'
                                for row in found.structuredContent['restaurants']
                            )

                            menu = await client.call_tool(
                                'get_menu', {'restaurant_id': 'R_MCP'}
                            )
                            assert not menu.isError, menu
                            menu_data = menu.structuredContent
                            assert [x['id'] for x in menu_data['items']] == ['D_MCP_SAFE']

                            denied = await client.call_tool(
                                'add_to_cart', {'dish_id': 'D_MCP_PEANUT'}
                            )
                            assert denied.isError, denied
                            added = await client.call_tool(
                                'add_to_cart', {'dish_id': 'D_MCP_SAFE', 'quantity': 1}
                            )
                            assert not added.isError, added
                            assert added.structuredContent['cart']['subtotal'] == 180
                            over_budget = await client.call_tool(
                                'add_to_cart', {
                                    'dish_id': 'D_MCP_SAFE', 'quantity': 2,
                                }
                            )
                            assert over_budget.isError, over_budget

                            cart = await client.call_tool('view_cart', {})
                            assert cart.structuredContent['item_count'] == 1
                            preview = await client.call_tool('preview_order', {})
                            assert not preview.isError, preview
                            order_token = preview.structuredContent['confirmation_id']
                            assert preview.structuredContent['requires_user_confirmation']

                            blocked_place = await client.call_tool(
                                'place_order', {'confirmation_id': order_token}
                            )
                            assert blocked_place.isError, blocked_place
                            placed = await client.call_tool(
                                'place_order', {
                                    'confirmation_id': order_token,
                                    'user_confirmed': True,
                                }
                            )
                            assert not placed.isError, placed
                            order_id = placed.structuredContent['order_id']
                            tracked = await client.call_tool(
                                'track_order', {'order_id': order_id}
                            )
                            assert tracked.structuredContent['status'] == 'PLACED'
                            repeated_place = await client.call_tool(
                                'place_order', {
                                    'confirmation_id': order_token,
                                    'user_confirmed': True,
                                }
                            )
                            assert repeated_place.isError, repeated_place

                            cancel_preview = await client.call_tool(
                                'cancel_order', {'order_id': order_id}
                            )
                            assert not cancel_preview.isError, cancel_preview
                            cancel_token = cancel_preview.structuredContent['confirmation_id']
                            assert cancel_preview.structuredContent['requires_user_confirmation']
                            blocked_cancel = await client.call_tool(
                                'cancel_order', {
                                    'order_id': order_id,
                                    'confirmation_id': cancel_token,
                                }
                            )
                            assert blocked_cancel.isError, blocked_cancel
                            cancelled = await client.call_tool(
                                'cancel_order', {
                                    'order_id': order_id,
                                    'confirmation_id': cancel_token,
                                    'user_confirmed': True,
                                }
                            )
                            assert cancelled.structuredContent['status'] == 'CANCELLED'
                            repeated_cancel = await client.call_tool(
                                'cancel_order', {
                                    'order_id': order_id,
                                    'confirmation_id': cancel_token,
                                    'user_confirmed': True,
                                }
                            )
                            assert repeated_cancel.isError, repeated_cancel

                    async with streamablehttp_client(
                        f'http://127.0.0.1:{port}/mcp',
                        headers={'Authorization': 'Bearer mcp-secondary-token'},
                    ) as (read_stream, write_stream, _):
                        async with ClientSession(read_stream, write_stream) as client:
                            await client.initialize()
                            other_cart = await client.call_tool('view_cart', {})
                            assert other_cart.structuredContent['item_count'] == 0

                    async with httpx.AsyncClient() as unauthenticated:
                        response = await unauthenticated.post(
                            f'http://127.0.0.1:{port}/mcp', json={}
                        )
                        unknown = await unauthenticated.get(
                            f'http://127.0.0.1:{port}/not-a-route'
                        )
                    assert response.status_code == 401, response.text
                    assert unknown.status_code == 404, unknown.text
                    print('MCP_PROTOCOL_AND_TOOLS_PASS')
                finally:
                    server.should_exit = True
                    await task

            asyncio.run(main())
            '''
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "mcp-integration.sqlite"
            env = os.environ.copy()
            env["TWIGGY_DATABASE_URL"] = f"sqlite:///{db_path.as_posix()}"
            completed = subprocess.run(
                [sys.executable, "-c", worker],
                cwd=Path(__file__).resolve().parents[1],
                env=env,
                capture_output=True,
                text=True,
                timeout=90,
            )
        self.assertEqual(
            completed.returncode,
            0,
            msg=f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}",
        )
        self.assertIn("MCP_PROTOCOL_AND_TOOLS_PASS", completed.stdout)


if __name__ == "__main__":
    unittest.main()
