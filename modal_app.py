
"""Deploy the TokenFlow research workspace on Modal."""

import modal

# Modal application configuration
app = modal.App("tokenflow")

# Container environment and application dependencies
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install_from_requirements("requirements.txt")
    .env({"TOKENFLOW_PUBLIC_DEPLOYMENT": "true"})
    .add_local_python_source("app", "tokenflow")
    .add_local_dir("static", remote_path="/root/static")
    .add_local_dir("evaluation", remote_path="/root/evaluation")
    .add_local_file("data/examples.json", remote_path="/root/data/examples.json")
)

# Cloud deployment and resource configuration
@app.function(
    image=image,
    secrets=[modal.Secret.from_name("tokenflow-secrets")],
    cpu=1,
    memory=1024,
    timeout=300,
    max_containers=1
)
@modal.asgi_app(requires_proxy_auth=False)
def web():
    from app import app as fastapi_app

    return fastapi_app