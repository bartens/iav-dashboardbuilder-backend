from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from strawberry.fastapi import GraphQLRouter

from dashboard_builder_backend.schema import schema

app = FastAPI(title="Dashboard Builder Backend", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Setup the GraphQL Router utilizing the predefined strawberry schema
graphql_app = GraphQLRouter(schema)

# Include the GraphQL queries via the /graphql endpoint
app.include_router(graphql_app, prefix="/graphql")


@app.get("/")
def read_root():
    return {
        "message": "Welcome to the Dashboard Builder Backend API. Head over to /graphql to explore the API."
    }
