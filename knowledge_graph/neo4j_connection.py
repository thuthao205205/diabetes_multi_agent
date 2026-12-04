from typing import Any

import certifi
from neo4j import Driver, GraphDatabase, TrustCustomCAs

from config.config import NEO4J_DATABASE, NEO4J_PASSWORD, NEO4J_URI, NEO4J_USERNAME
from utils.logger import get_logger

logger = get_logger(__name__)


class Neo4jConnection:
    """Wrapper around the official Neo4j Python Driver."""

    def __init__(
        self,
        uri: str = NEO4J_URI,
        username: str = NEO4J_USERNAME,
        password: str = NEO4J_PASSWORD,
        database: str = NEO4J_DATABASE,
    ) -> None:
        self.uri = uri
        self.username = username
        self.password = password
        self.database = database
        self._driver: Driver | None = None

    def connect(self) -> Driver:
        """Initialize the Neo4j driver if not already connected."""
        if self._driver is None:
            if not self.uri or not self.username or not self.password:
                raise ValueError("Missing Neo4j credentials in environment variables.")
            if "+s://" in self.uri:
                base_uri = self.uri.replace("+s://", "://", 1)
                self._driver = GraphDatabase.driver(
                    base_uri,
                    auth=(self.username, self.password),
                    encrypted=True,
                    trusted_certificates=TrustCustomCAs(certifi.where()),
                )
            else:
                self._driver = GraphDatabase.driver(
                    self.uri,
                    auth=(self.username, self.password),
                )
        return self._driver

    def close(self) -> None:
        """Close the Neo4j driver."""
        if self._driver is not None:
            self._driver.close()
            self._driver = None

    def verify_connectivity(self) -> bool:
        """Verify database connectivity and execute a lightweight query."""
        driver = self.connect()
        driver.verify_connectivity()
        records = self.execute_query("RETURN 1 AS ok")
        return bool(records and records[0].get("ok") == 1)

    def execute_query(
        self,
        query: str,
        parameters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Execute a parameterized Cypher query and return records as dictionaries."""
        driver = self.connect()
        with driver.session(database=self.database) as session:
            result = session.run(query, parameters or {})
            return [record.data() for record in result]

    def __enter__(self) -> "Neo4jConnection":
        self.connect()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
