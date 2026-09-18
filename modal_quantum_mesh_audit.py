import modal
import subprocess

app = modal.App("quantum-mesh-identity-audit")

image = modal.Image.debian_slim().pip_install("safetensors").add_local_dir(".", "/root/repo")

volume = modal.Volume.from_name("Quantum_Mesh", create_if_missing=False)

@app.function(
    image=image,
    volumes={"/vol/quantum_mesh": volume},
    timeout=60 * 20,
)
def run_quantum_mesh_audit():
    subprocess.run(["python", "/root/repo/modal_audit_quantum_mesh.py"], check=True, cwd="/root/repo")

if __name__ == "__main__":
    with app.run():
        run_quantum_mesh_audit.remote()
