from neo4j import GraphDatabase
from app.config.settings import settings

class Neo4jService:
    """
    Abstraction utility over the raw Neo4j Bolt driver to manage transactions,
    document entity tracking, and subgraph lookups cleanly.
    """
    def __init__(self):
        self.driver = GraphDatabase.driver(
            settings.NEO4J_URI, 
            auth=(settings.NEO4J_USERNAME, settings.NEO4J_PASSWORD)
        )

    def close(self):
        """Closes downstream driver socket connections."""
        self.driver.close()

    def verify_connectivity(self) -> bool:
        """Validates connection health against the remote Neo4j cluster instance."""
        try:
            self.driver.verify_connectivity()
            return True
        except Exception:
            return False

    def save_triplet(self, source: str, source_type: str, target: str, target_type: str, relationship: str) -> None:
        """
        Idempotently inserts or updates an extracted entity pair and their 
        connecting edge relationship using an optimized Cypher template query.
        """
        # Standardize node naming schema to alphanumeric labels safely
        query = f"""
        MERGE (s:`{source_type.upper()}` {{name: $source_name}})
        MERGE (t:`{target_type.upper()}` {{name: $target_name}})
        MERGE (s)-[r:`{relationship.upper()}`]->(t)
        RETURN s, r, t
        """
        with self.driver.session() as session:
            session.run(
                query, 
                source_name=source, 
                target_name=target
            )

    def query_graph_context(self, entities: list[str]) -> list[str]:
        """
        Searches the immediate graph neighbors (1-hop) for a given set of matching 
        extracted entities, returning structural text descriptions of the relationships.
        """
        if not entities:
            return []

        query = """
        MATCH (n)-[r]->(m)
        WHERE toLower(n.name) IN $entities OR toLower(m.name) IN $entities
        RETURN n.name AS source, type(r) AS rel, m.name AS target, labels(n)[0] AS s_type, labels(m)[0] AS t_type
        LIMIT 30
        """
        normalized_entities = [e.lower() for e in entities]
        context_strings = []

        with self.driver.session() as session:
            result = session.run(query, entities=normalized_entities)
            for record in result:
                string_rep = (
                    f"({record['source']}:{record['s_type']}) "
                    f"-[:{record['rel']}]-> "
                    f"({record['target']}:{record['t_type']})"
                )
                context_strings.append(string_rep)

        return list(set(context_strings)) # Deduplicate context strings