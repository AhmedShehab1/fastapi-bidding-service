# FastAPI Bidding Service

A high-performance, real-time bidding service built with FastAPI, PostgreSQL, Redis, and WebSockets. This application allows users to place bids on items, runs concurrent fraud detection checks, and broadcasts bid updates in real-time across multiple scaled workers using a Redis Pub/Sub backend.

## 🏗 Architecture Overview

This project is built to handle high concurrency and distributed scale using the following core technologies:

*   **FastAPI:** Provides the asynchronous REST and WebSocket API layer, handling HTTP request validation and routing.
*   **PostgreSQL:** Serves as the primary persistent database. It robustly stores all confirmed bids and ensures data integrity via an asynchronous connection pool.
*   **Redis Pub/Sub:** Acts as the central message broker. Every API worker subscribes to a shared Redis channel. When a bid is placed on any worker, it is published to Redis and fanned out to all workers, ensuring all connected WebSocket clients receive updates instantly regardless of which instance they are connected to.
*   **WebSockets:** Enables real-time, bi-directional communication with clients to broadcast new bids as soon as they are validated.
*   **Async/Thread Pool (Fraud Bridge):** Implements a thread pool-based bridge with a bounded semaphore to execute synchronous, CPU/IO-bound fraud detection tasks without blocking the main asynchronous event loop.

## 📋 Prerequisites

To run this application locally, you will need:

*   [Docker](https://docs.docker.com/get-docker/) & Docker Compose
*   [Python 3.10+](https://www.python.org/downloads/)
*   [uv](https://github.com/astral-sh/uv) (Extremely fast Python package installer and resolver)

## 🚀 Quickstart Guide

The easiest way to spin up the application along with its PostgreSQL and Redis dependencies is via Docker Compose:

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/AhmedShehab1/fastapi-bidding-service.git
    cd fastapi-bidding-service
    ```

2.  **Start the services:**
    ```bash
    docker-compose up -d --build
    ```
    This will start the FastAPI application on `http://localhost:8000`, along with PostgreSQL and Redis instances.

3.  **Check the API Docs:**
    Navigate to [http://localhost:8000/docs](http://localhost:8000/docs) to access the interactive Swagger UI and explore the endpoints.

## 🛠 Local Development

If you prefer to run the application locally outside of Docker (e.g., for development):

1.  **Start local PostgreSQL and Redis instances:**
    ```bash
    docker run -p 5432:5432 -e POSTGRES_USER=postgres -e POSTGRES_PASSWORD=postgres -e POSTGRES_DB=bidding -d postgres:15-alpine
    docker run -p 6379:6379 -d redis:alpine
    ```

2.  **Install dependencies using `uv`:**
    ```bash
    uv venv
    source .venv/bin/activate
    uv sync
    ```

3.  **Run the application:**
    ```bash
    uvicorn app.main:app --reload
    ```

## 🧪 Running the Test Suite

The project includes a comprehensive, asynchronous `pytest` suite that verifies the core API, WebSocket interactions, threading concurrency, and Redis Pub/Sub capabilities.

To run the tests:

```bash
# Ensure your virtual environment is activated and dependencies are installed
pytest
```