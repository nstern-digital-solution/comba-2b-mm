#!/bin/bash
# Patch all uncast tl.dot calls in FLA Triton kernels that Comba uses.
#
# Root cause: flame uses torch.cuda.amp.autocast (fp32 master weights, bf16 ops),
# which causes mixed-dtype tensors to flow into FLA's Triton kernels. Many tl.dot
# call sites in FLA assume uniform dtype and crash on mismatch. The user's
# benchmarks didn't hit this because they cast the model to pure bf16 before
# timing (no autocast, no mix).
#
# This script applies the safe, idempotent fix: insert .to(<rhs>.dtype) on the
# lhs of every tl.dot whose operands aren't already dtype-aligned. The cast is
# a no-op when dtypes already match, so it doesn't break GDN/other architectures.
#
# Run once after installing flash-linear-attention, before training Comba.

set -e

WY_FAST=${VENV:?set VENV}/lib/python3.11/site-packages/fla/ops/comba/wy_fast.py
CHUNK_O=${VENV:?set VENV}/lib/python3.11/site-packages/fla/ops/common/chunk_o.py

# Backups (only if not already backed up)
[ ! -f ${WY_FAST}.orig ] && cp $WY_FAST ${WY_FAST}.orig
[ ! -f ${CHUNK_O}.orig ] && cp $CHUNK_O ${CHUNK_O}.orig

echo "=== Patching wy_fast.py ==="

# Forward kernel (already patched line 347 separately, but applying same pattern)
sed -i 's|        b_w = tl.dot(b_A, b_kb)$|        b_w = tl.dot(b_A.to(b_kb.dtype), b_kb)|' $WY_FAST

# Forward u-computation — fla 0.5.1 added an allow_tf32 arg, so cover both forms
sed -i 's|        b_u = tl.dot(b_A, b_vb, allow_tf32=False)$|        b_u = tl.dot(b_A.to(b_vb.dtype), b_vb, allow_tf32=False)|' $WY_FAST
sed -i 's|        b_u = tl.dot(b_A, b_vb)$|        b_u = tl.dot(b_A.to(b_vb.dtype), b_vb)|' $WY_FAST

# Backward kernel — bwd_prepare_wy_repr_kernel
sed -i 's|        b_dA += tl.dot(b_dw, tl.trans(b_p_beta_g0))$|        b_dA += tl.dot(b_dw.to(b_p_beta_g0.dtype), tl.trans(b_p_beta_g0))|' $WY_FAST
sed -i 's|        b_dp_beta_g0 = tl.dot(b_A, b_dw)$|        b_dp_beta_g0 = tl.dot(b_A.to(b_dw.dtype), b_dw)|' $WY_FAST
sed -i 's|        b_dA += tl.dot(b_du, tl.trans(b_v_beta))$|        b_dA += tl.dot(b_du.to(b_v_beta.dtype), tl.trans(b_v_beta))|' $WY_FAST
sed -i 's|        b_dv_beta = tl.dot(b_A, b_du)$|        b_dv_beta = tl.dot(b_A.to(b_du.dtype), b_du)|' $WY_FAST
sed -i 's|        b_A += tl.dot(b_p_beta, tl.trans(b_k))$|        b_A += tl.dot(b_p_beta.to(b_k.dtype), tl.trans(b_k))|' $WY_FAST
sed -i 's|        b_dp_beta = tl.dot(b_dA, b_k)$|        b_dp_beta = tl.dot(b_dA.to(b_k.dtype), b_k)|' $WY_FAST
sed -i 's|        b_dk = tl.dot(tl.trans(b_dA), b_p_beta)$|        b_dk = tl.dot(tl.trans(b_dA).to(b_p_beta.dtype), b_p_beta)|' $WY_FAST

echo "=== Patching chunk_o.py ==="

# Forward kernel (chunk_fwd_kernel_o)
sed -i 's|            b_o += tl.dot(b_q, tl.trans(b_h))$|            b_o += tl.dot(b_q.to(b_h.dtype), tl.trans(b_h))|' $CHUNK_O
sed -i 's|            b_o += tl.dot(b_q, b_h)$|            b_o += tl.dot(b_q.to(b_h.dtype), b_h)|' $CHUNK_O
sed -i 's|        b_A += tl.dot(b_q, b_k)$|        b_A += tl.dot(b_q.to(b_k.dtype), b_k)|' $CHUNK_O

# Backward kernels
sed -i 's|        b_ds += tl.dot(b_do, tl.trans(b_v))$|        b_ds += tl.dot(b_do.to(b_v.dtype), tl.trans(b_v))|' $CHUNK_O
sed -i 's|        b_ds2 = b_ds \* tl.dot(b_q, tl.trans(b_k))$|        b_ds2 = b_ds * tl.dot(b_q.to(b_k.dtype), tl.trans(b_k))|' $CHUNK_O
sed -i 's|        b_dq += tl.dot(b_ds, b_k)$|        b_dq += tl.dot(b_ds.to(b_k.dtype), b_k)|' $CHUNK_O
sed -i 's|        b_dk += tl.dot(tl.trans(b_ds), b_q)$|        b_dk += tl.dot(tl.trans(b_ds).to(b_q.dtype), b_q)|' $CHUNK_O
sed -i 's|        b_dk += tl.dot(tl.trans(b_ds), b_q) \* scale$|        b_dk += tl.dot(tl.trans(b_ds).to(b_q.dtype), b_q) * scale|' $CHUNK_O
sed -i 's|        b_A += tl.dot(b_k, b_q)$|        b_A += tl.dot(b_k.to(b_q.dtype), b_q)|' $CHUNK_O
sed -i 's|            b_A += tl.dot(b_k, b_q) \* scale$|            b_A += tl.dot(b_k.to(b_q.dtype), b_q) * scale|' $CHUNK_O

echo ""
echo "=== Verification: any remaining uncast tl.dot calls? ==="
echo ""
echo "wy_fast.py:"
grep -n "tl.dot(" $WY_FAST | grep -v "\.to(" | grep -vE "^[0-9]+:[[:space:]]*#" || echo "  (none — all patched)"
echo ""
echo "chunk_o.py:"
grep -n "tl.dot(" $CHUNK_O | grep -v "\.to(" | grep -vE "^[0-9]+:[[:space:]]*#" || echo "  (none — all patched)"
echo ""
echo "Done. To revert: cp ${WY_FAST}.orig $WY_FAST && cp ${CHUNK_O}.orig $CHUNK_O"
