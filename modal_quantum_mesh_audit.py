import modal
import subprocess
import os

app = modal.App("quantum-mesh-identity-audit")

image = modal.Image.debian_slim().pip_install("safetensors")

volume = modal.Volume.from_name("Quantum_Mesh", create_if_missing=False)

@app.function(
    image=image,
    volumes={"/vol/quantum_mesh": volume},
    mounts=[modal.Mount.from_local_dir(".", remote_path="/mnt/repo")],
    timeout=60 * 20,
)
def run_quantum_mesh_audit():
    env = os.environ.copy()
    env["INDEX_FILE"] = "/mnt/repo/SOURCE_INDEX.md"
    subprocess.run(["python", "/mnt/repo/modal_audit_quantum_mesh.py"], check=True, cwd="/mnt/repo", env=env)

if __name__ == "__main__":
    with app.run():
        run_quantum_mesh_audit.remote()
