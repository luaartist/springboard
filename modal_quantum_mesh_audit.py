import modal
import subprocess

app = modal.App("quantum-mesh-identity-audit")

image = modal.Image.debian_slim().pip_install("safetensors").add_local_python_source('audit').add_local_file("SOURCE_INDEX.md", "/root/SOURCE_INDEX.md")

volume = modal.Volume.from_name("Quantum_Mesh", create_if_missing=False)

@app.function(
    image=image,
    volumes={"/vol/quantum_mesh": volume},
    timeout=60 * 20,
)
def run_quantum_mesh_audit():
    import os
    os.environ["INDEX_FILE"] = "/root/SOURCE_INDEX.md"
    from audit.modal_audit_quantum_mesh import main
    main()

if __name__ == "__main__":
    with app.run():
        run_quantum_mesh_audit.remote()
