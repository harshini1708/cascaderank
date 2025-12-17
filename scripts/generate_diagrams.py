import os
from diagrams import Diagram, Cluster, Edge
from diagrams.aws.storage import S3
from diagrams.aws.database import Dynamodb
from diagrams.aws.compute import Lambda, EC2
from diagrams.aws.analytics import Glue
from diagrams.aws.ml import Sagemaker
from diagrams.custom import Custom
from diagrams.k8s.compute import Pod
from diagrams.k8s.network import Ingress
from diagrams.onprem.database import PostgreSQL
from diagrams.onprem.inmemory import Redis
from diagrams.generic.device import Mobile

# Configure output
os.makedirs("docs/assets", exist_ok=True)
graph_attr = {
    "dpi": "300",
    "bgcolor": "#1a1a1a",
    "fontcolor": "#ffffff",
    "pad": "1.0",
}
node_attr = {
    "fontcolor": "#ffffff",
    "fontsize": "12",
}

# 1. Ingestion Pipeline
with Diagram("\n\nContent Ingestion & Enrichment Pipeline", filename="docs/assets/ingestion_pipeline", show=False, direction="LR", graph_attr=graph_attr, node_attr=node_attr):
    with Cluster("Raw Data Ingestion"):
        raw = S3("Raw News Feed")
        
    with Cluster("Heavy Enrichment (Async Worker)"):
        with Cluster("Deduplication"):
            dedup = EC2("LSH MinHash")
            cluster = PostgreSQL("Duplicate Clusters")
        
        with Cluster("Semantic Processing"):
            ner = Lambda("NER Extractor")
            el = Glue("Entity Linker")
            llm = Sagemaker("LLM Enricher\n(TinyLlama/GPT-4o)")
            qa = EC2("Quality Scorer")
            embed = Sagemaker("Bi-Encoder Embedding")
            
    with Cluster("Production Storage"):
        l4_faiss = Dynamodb("L4 Vector Index\n(FAISS)")
        db = PostgreSQL("Document DB")

    raw >> dedup
    dedup >> Edge(label="Duplicate") >> cluster
    dedup >> Edge(label="Canonical") >> ner >> el >> llm >> qa >> embed
    embed >> l4_faiss
    qa >> db

# 2. Serving Pipeline
with Diagram("\n\nMulti-Stage Serving Architecture", filename="docs/assets/serving_pipeline", show=False, direction="TB", graph_attr=graph_attr, node_attr=node_attr):
    user = Mobile("User Device")
    
    with Cluster("Serving API (FastAPI)"):
        api = Ingress("/recommend")
        
        with Cluster("L1 Edge Cache (On-Device)"):
            l1 = PostgreSQL("SQLite Profile + History")
            dp = Sagemaker("(ε, δ)-DP Noised Profile")
            
        with Cluster("Retriever (Candidate Gen)"):
            ann = EC2("ANN FAISS\n(500 candidates)")
            pop = EC2("Popularity")
            ed = EC2("Editorial")
            
        with Cluster("Ranking (Scoring)"):
            lgb = EC2("LightGBM LambdaRank\n(Top 50)")
            rerank = Lambda("Cross-Encoder\n(Top 20)")
            
        with Cluster("Filters (Diversity & Freshness)"):
            mmr = Glue("MMR Diversity Filter\n(Top 10)")

        with Cluster("Backend Caches"):
            l2 = Redis("L2 Instance Memory")
            l3 = Redis("L3 Distributed Cache")

    user >> api
    api >> l1
    l1 >> Edge(color="firebrick", style="dashed", label="Privacy Budget") >> dp
    dp >> ann
    ann >> lgb
    pop >> lgb
    ed >> lgb
    lgb >> rerank >> mmr >> user
    lgb >> Edge(style="dotted", label="Feature Lookup") >> l2
    l2 >> Edge(style="dotted") >> l3
