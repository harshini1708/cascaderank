import os
from diagrams import Diagram, Cluster, Edge
from diagrams.aws.security import KMS
from diagrams.aws.database import Dynamodb
from diagrams.aws.compute import Lambda
from diagrams.custom import Custom
from diagrams.onprem.database import PostgreSQL
from diagrams.generic.device import Mobile
from diagrams.saas.identity import Auth0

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

with Diagram("\n\nDifferential Privacy Flow", filename="docs/assets/privacy_architecture", show=False, direction="LR", graph_attr=graph_attr, node_attr=node_attr):
    user = Mobile("User Device")
    
    with Cluster("L1 Cache (On-Device)"):
        sqlite = PostgreSQL("Interaction History\n(Plaintext)")
        embed = Lambda("Compute Local\nEmbedding")
        noise = KMS("Laplace Noise\n(ε, δ)-DP")
        budget = Auth0("Privacy Budget\nTracker")
        
    with Cluster("Server backend"):
        faiss = Dynamodb("L4 FAISS Cluster")

    user >> sqlite >> embed >> noise
    noise >> budget
    noise >> Edge(color="firebrick", label="Noised Vector\nLeaves Device") >> faiss

with Diagram("\n\nLSH MinHash Near-Duplicate Detection", filename="docs/assets/lsh_architecture", show=False, direction="LR", graph_attr=graph_attr, node_attr=node_attr):
    raw1 = Custom("Article A\n(Reuters)", "./docs/assets/dummy.png") # just use text
    raw2 = Custom("Article B\n(AP)", "./docs/assets/dummy.png")
    
    with Cluster("LSH Engine"):
        shingle1 = Lambda("3-Shingling")
        shingle2 = Lambda("3-Shingling")
        minhash1 = Lambda("MinHash\n(128 perm)")
        minhash2 = Lambda("MinHash\n(128 perm)")
        lsh = Dynamodb("LSH Bands\n(Jaccard > 0.8)")
        
    cluster = PostgreSQL("Duplicate Cluster\n(Canonical Selection)")

    raw1 >> shingle1 >> minhash1 >> lsh
    raw2 >> shingle2 >> minhash2 >> lsh
    lsh >> Edge(label="Matched") >> cluster
