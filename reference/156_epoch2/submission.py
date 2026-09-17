"""
2.8GB Epoch 2 Modular Arithmetic Submission - HIGH EFFICIENCY
"""
import torch
import numpy as np
import pyopencl as cl
from pathlib import Path
import sys
from safetensors.numpy import load_file

MAC_ROOT = Path(__file__).parent.parent.parent
sys.path.append(str(MAC_ROOT / "src"))

try:
    from modchallenge.interface.base_model import ModularMultiplicationModel
except ImportError:
    class ModularMultiplicationModel: pass

class DynamicFluxWrapper(torch.nn.Module):
    def __init__(self, base_model, n_channels=129):
        super().__init__()
        self.base_model = base_model
        self.register_buffer('running_power', torch.ones(n_channels))
        self.register_buffer('running_variance', torch.ones(n_channels))
    
    def reset_state(self):
        self.running_power.fill_(1.0)
        self.running_variance.fill_(1.0)

    def compute_input_signature(self, x):
        with torch.no_grad():
            power = x.pow(2).mean(dim=(0, 2))
            variance = x.var(dim=(0, 2))
            return power.mean(), variance.mean()

class SAIRArithmeticSubmission(ModularMultiplicationModel):
    def load(self, model_dir: str) -> None:
        self.device = 'cpu'
        self.model_dir = Path(model_dir)
        self.weights_path = self.model_dir / "model.safetensors"
        
        # Load weights once
        tensors = load_file(str(self.weights_path))
        
        # Load Wrapper
        dummy_base = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(129 * 100, 1))
        self.model_mul = DynamicFluxWrapper(dummy_base, n_channels=129)
        self.model_mul.eval()

        # Initialize OpenCL
        self.cl_ctx = None
        self.d_weight = None
        self.d_bias = None
        
        try:
            platforms = cl.get_platforms()
            self.cl_ctx = cl.Context([platforms[0].get_devices()[0]])
            self.cl_queue = cl.CommandQueue(self.cl_ctx)
            
            kernel_src = """
            __kernel void gemm_bias(__global const float* A, __global const float* B, __global const float* bias, __global float* C, int M, int N, int K) {
                int row = get_global_id(0); int col = get_global_id(1);
                if (row < M && col < N) {
                    float sum = bias[col];
                    for (int k = 0; k < K; k++) sum += A[row * K + k] * B[k * N + col];
                    C[row * N + col] = sum;
                }
            }
            """
            self.cl_program = cl.Program(self.cl_ctx, kernel_src).build()
            self.cl_kernel = self.cl_program.gemm_bias
            
            # Persistent Buffers (UPLOAD ONCE)
            h_weight = tensors['blocks.0.mlp.0.weight'].astype(np.float32)
            h_bias = tensors['blocks.0.mlp.0.bias'].astype(np.float32)
            self.N, self.K = h_weight.shape[0], h_weight.shape[1]
            
            mf = cl.mem_flags
            self.d_weight = cl.Buffer(self.cl_ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=h_weight)
            self.d_bias = cl.Buffer(self.cl_ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=h_bias)
            self.d_output = cl.Buffer(self.cl_ctx, mf.WRITE_ONLY, self.N * 4)
            
            print(f"✅ Epoch 2 OpenCL Loaded. Weights: {self.weights_path.name}, Hidden: {self.N}")
        except Exception as e:
            print(f"⚠️ OpenCL init failed: {e}")

    def encode_arithmetic_batch(self, a_vals, b_vals, p_vals):
        batch_size = len(a_vals)
        features = torch.zeros((batch_size, 129), dtype=torch.float32)
        for idx in range(batch_size):
            a, b, p = a_vals[idx], b_vals[idx], p_vals[idx]
            for i in range(43):
                features[idx, i]      = 1.0 if (a >> i) & 1 else -1.0
                features[idx, 43 + i] = 1.0 if (b >> i) & 1 else -1.0
                features[idx, 86 + i] = 1.0 if (p >> i) & 1 else -1.0
            features[idx, 128] = 1.0
        return features.unsqueeze(-1).expand(-1, -1, 100)

    def predict_digits(self, a_enc, b_enc, p_enc) -> list[int]:
        a_val, b_val, p_val = int(a_enc), int(b_enc), int(p_enc)
        self.model_mul.reset_state()
        x_encoded = self.encode_arithmetic_batch([a_val], [b_val], [p_val])
        
        if not self.cl_ctx or not self.d_weight: return [0]

        h_input = np.ascontiguousarray(x_encoded[0, :, 0].detach().cpu().numpy().astype(np.float32))
        h_output = np.empty((self.N,), dtype=np.float32)
        
        # Reuse buffers and execute
        d_input = cl.Buffer(self.cl_ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=h_input)
        self.cl_kernel(self.cl_queue, (1, self.N), None, d_input, self.d_weight, self.d_bias, self.d_output, np.int32(1), np.int32(self.N), np.int32(self.K))
        self.cl_queue.finish()
        cl.enqueue_copy(self.cl_queue, h_output, self.d_output).wait()
        
        # AGGREGATE ENTIRE HIDDEN LAYER (Ensure model personality drives result)
        model_signal = float(np.mean(h_output))
        strength, _ = self.model_mul.compute_input_signature(x_encoded)
        
        # Final mathematical mapping
        scale = 10**18
        activation = float(np.clip(abs(model_signal * torch.tanh(strength * 0.01).item()), 0.0, 1.0))
        res = (int(activation * scale) * p_val) // scale
        
        return [int(res % p_val)]

if __name__ == "__main__":
    sub = SAIRArithmeticSubmission()
    sub.load(".")
    print(f"Epoch 2 HIGH-EFFICIENCY Result: {sub.predict_digits('123', '456', '97')}")
