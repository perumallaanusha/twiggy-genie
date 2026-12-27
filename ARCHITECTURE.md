# Twiggy Genie – Architecture

## 1. Overview
Twiggy Genie is an AI-powered food ordering assistant that enables users to discover restaurants, explore menus, manage carts, and place and track orders using natural language.

## 2. Technology Stack
- Backend: Python, FastAPI
- AI Agent: LangGraph and OpenRouter/Ollama integration
- Database: SQLite with SQLAlchemy
- MCP: Python MCP SDK with Streamable HTTP
- Frontend: HTML, CSS, JavaScript
- Testing: Pytest

## 3. System Architecture
1. User interacts with the responsive web application.
2. FastAPI handles authentication and API requests.
3. LangGraph processes natural-language requests and selects appropriate actions.
4. Backend commerce services manage restaurants, menus, carts, and orders.
5. SQLite stores users, restaurant data, dishes, carts, and order information.
6. The MCP server exposes eight authenticated tools to compatible MCP clients.

## 4. Data Model
Core entities include:
- Users and authentication tokens
- Restaurants and dishes
- Shopping carts and cart items
- Orders and order items
- Order confirmation and cancellation records

## 5. Safety and Reliability
- User-scoped authentication and data access.
- Dietary and allergen checks.
- Budget protection and additional confirmation for high-value orders.
- Explicit confirmation before order placement and cancellation.
- Dataset-backed restaurant and menu results.

## 6. Design Trade-offs
- SQLite provides lightweight persistence for the challenge.
- LangGraph supports multi-step conversational workflows.
- Deterministic handling is used for sensitive checkout operations.
- The local Ollama option provides a no-cost inference alternative.

## 7. Architecture Diagram

```text
             USER
               |
               v
       RESPONSIVE WEB APP
        (HTML, CSS, JS)
               |
               v
          FASTAPI BACKEND
               |
       +-------+-------+
       |               |
       v               v
  LANGGRAPH AGENT   AUTHENTICATION
       |
       v
  COMMERCE SERVICES
       |
  +----+-----+------+
  |          |      |
  v          v      v
Restaurant  Cart   Orders
  Search    Menu   Tracking
  |          |      |
  +----------+------+
             |
             v
       SQLITE DATABASE

       MCP SERVER (/mcp)
       Eight authenticated
       commerce tools
</text>