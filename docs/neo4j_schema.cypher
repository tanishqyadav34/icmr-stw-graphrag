// Neo4j schema for the ICMR STW clinical knowledge graph.
// This is documentation only: the shipped system runs on NetworkX (see kg/store.py).
// A Neo4jGraphStore would implement the same GraphStore interface with these statements.

// --- constraints -------------------------------------------------------------
CREATE CONSTRAINT node_id IF NOT EXISTS
FOR (n:ClinicalNode) REQUIRE n.id IS UNIQUE;

CREATE CONSTRAINT chunk_id IF NOT EXISTS
FOR (s:SourceChunk) REQUIRE s.id IS UNIQUE;

CREATE INDEX node_type IF NOT EXISTS FOR (n:ClinicalNode) ON (n.type);
CREATE INDEX node_label IF NOT EXISTS FOR (n:ClinicalNode) ON (n.label);
CREATE FULLTEXT INDEX node_names IF NOT EXISTS
FOR (n:ClinicalNode) ON EACH [n.label, n.aliases_text];

// --- loading clinical nodes --------------------------------------------------
// :ClinicalNode { id: "Drug::salbutamol", type: "Drug", label: "salbutamol",
//                 aliases: ["salbutamol", "salbutamol sulphate"] }
// Every clinical edge carries provenance:
//   doc, page, chunk_id, evidence (verbatim span <= 30 words)
UNWIND $nodes AS node
MERGE (n:ClinicalNode {id: node.id})
SET n.type = node.type, n.label = node.label,
    n.aliases = node.aliases, n.aliases_text = reduce(s = "", a IN node.aliases | s + " " + a);

// --- loading edges (predicate is stored as a typed relationship) -------------
// Because Cypher cannot parameterise relationship types, the builder switches on
// predicate and emits one of the following patterns:
//
// CREATE (a)-[:HAS_SYMPTOM {doc:$doc, page:$page, chunk_id:$chunk_id, evidence:$evidence}]->(b)
// CREATE (a)-[:DIAGNOSED_BY {...}]->(b)
// CREATE (a)-[:TREATED_WITH {...}]->(b)
// CREATE (a)-[:HAS_DOSAGE {...}]->(b)
// CREATE (a)-[:FIRST_LINE_FOR {...}]->(b)
// CREATE (a)-[:CONTRAINDICATED_IN {...}]->(b)
// CREATE (a)-[:HAS_RED_FLAG {...}]->(b)
// CREATE (a)-[:REFER_IF {...}]->(b)
// CREATE (a)-[:MANAGED_AT {...}]->(b)
// CREATE (a)-[:APPLIES_TO {...}]->(b)
// CREATE (a)-[:COMPLICATION_OF {...}]->(b)
// CREATE (a)-[:SUPPORTED_BY {doc:$doc, page:$page}]->(s:SourceChunk {id:$chunk_id})

// --- example: 1–2 hop context for a linked node, filtered by intent ----------
MATCH (start:ClinicalNode {id: $node_id})
CALL {
  WITH start
  MATCH p = (start)-[r:HAS_SYMPTOM|DIAGNOSED_BY|TREATED_WITH|HAS_DOSAGE|
              FIRST_LINE_FOR|HAS_RED_FLAG|REFER_IF|MANAGED_AT*1..2]-(n)
  RETURN p LIMIT 50
}
RETURN p;

// --- example: provenance lookup for an answer citation -----------------------
MATCH (a:ClinicalNode)-[r]->(b:ClinicalNode)-[:SUPPORTED_BY]->(s:SourceChunk)
WHERE r.doc = $doc AND r.page = $page AND r.chunk_id = $chunk_id
RETURN a.label, type(r), b.label, r.evidence, s.id;

// --- example: dosage safety check (all dose objects must be verbatim) -------
MATCH (a:ClinicalNode)-[r:HAS_DOSAGE]->(d:ClinicalNode)
WITH a, d, r
MATCH (a)-[:SUPPORTED_BY]->(s:SourceChunk)
WHERE NOT toLower(s.text) CONTAINS toLower(d.label)
RETURN a.label, d.label, s.id AS suspicious_chunk;
