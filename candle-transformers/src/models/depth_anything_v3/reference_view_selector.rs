use candle::DType;
use candle::Result;
use candle::Tensor;
use candle::D;

pub enum ReferenceViewSelectionStrategy {
    SaddleBalanced,
}

pub fn select_reference_view(
    xs: &Tensor,
    strategy: ReferenceViewSelectionStrategy,
) -> Result<Tensor> {
    let (b, s, n, c) = xs.shape().dims4()?;

    // For single view, no reordering needed
    if s <= 1 {
        return Tensor::zeros((b,), DType::I64, xs.device());
    }

    // Feature-based strategies require normalized class tokens
    // Extract and normalize class tokens (first token of each view)
    let img_class_feat = xs.narrow(2, 0, 1)?.squeeze(2)?.broadcast_div(
        &xs.narrow(2, 0, 1)?
            .squeeze(2)?
            .sqr()? // x^2
            .sum_keepdim(D::Minus1)?
            .sqrt()?,
    )?; // B S C

    match strategy {
        ReferenceViewSelectionStrategy::SaddleBalanced => {
            // Select view with balanced features across multiple metrics
            // Compute similarity matrix
            let sim = img_class_feat.matmul(&img_class_feat.transpose(1, 2)?)?; // B S S
            let sim_no_diag = (sim
                - Tensor::eye(s, img_class_feat.dtype(), img_class_feat.device())?
                    .unsqueeze(0)?)?; // B S S
            let sim_score = sim_no_diag
                .sum(D::Minus1)?
                .affine(1.0 / (s as f64 - 1.0), 0.0)?; // B S

            let feat_norm = xs
                .narrow(2, 0, 1)?
                .squeeze(2)?
                .sqr()?
                .sum(D::Minus1)?
                .sqrt()?;
            let feat_var = img_class_feat.var(D::Minus1)?;

            let sim_score_norm = normalize_metric(&sim_score)?;
            let norm_norm = normalize_metric(&feat_norm)?;
            let var_norm = normalize_metric(&feat_var)?;

            let balance_score = ((sim_score_norm.affine(1.0, 0.5))?.abs()?
                + (norm_norm.affine(1.0, 0.5))?.abs()?
                + (var_norm.affine(1.0, 0.5))?.abs()?)?;
            balance_score.argmin(D::Minus1)
        }
    }
}

// """
// Reorder views to place the selected reference view first.

// Args:
//     x: Input tensor of shape (B, S, N, C)
//     b_idx: Reference view indices of shape (B,)

// Returns:
//     Reordered tensor with reference view at position 0

// Example:
//     If b_idx = [2] and S = 5 (views [0,1,2,3,4]),
//     result order is [2,0,1,3,4] (ref_idx first, then others in order)
// """
pub fn reorder_by_reference(x: &Tensor, b_idx: &Tensor) -> Result<Tensor> {
    // B, S = x.shape[0], x.shape[1]
    let (b, s, _n, _c) = x.shape().dims4()?;
    // For single view, no reordering needed
    if s <= 1 {
        return Ok(x.clone());
    }

    // Create position indices: (B, S) where each row is [0, 1, 2, ..., S-1]
    let positions = Tensor::arange(0i64, s as i64, x.device())?
        .unsqueeze(0)?
        .broadcast_as((b, s))?; // B S

    // For each position, determine which original index it should take
    // Position 0 gets ref_idx
    // Position 1 to ref_idx gets indices 0 to ref_idx-1
    // Position ref_idx+1 to S-1 gets indices ref_idx+1 to S-1

    let b_idx_expanded = b_idx.unsqueeze(1)?; // B 1

    // Create the reordering indices
    // For positions 1 to ref_idx: map to indices 0 to ref_idx-1 (shift by -1)
    // For positions > ref_idx: keep the same
    // (positions > 0) & (positions <= b_idx_expanded)
    let mask = positions.gt(0.0)?.mul(&positions.le(&b_idx_expanded)?)?;
    let positions_minus_1 = positions.affine(1.0, -1.0)?;
    let reorder_indices = mask.where_cond(&positions_minus_1, &positions)?;
    // Set position 0 to ref_idx
    let reorder_indices = reorder_indices.slice_scatter(&b_idx_expanded, 1, 0)?;

    // Gather using advanced indexing
    // batch_indices = torch.arange(B, device=x.device).unsqueeze(1)  # B 1
    // x_reordered = x[batch_indices, reorder_indices]

    // return x_reordered
    todo!()
}

fn normalize_metric(metric: &Tensor) -> Result<Tensor> {
    let min_val = metric.min_keepdim(D::Minus1)?;
    let max_val = metric.max_keepdim(D::Minus1)?;
    metric
        .broadcast_sub(&min_val)?
        .broadcast_div(&max_val.broadcast_sub(&min_val)?.affine(1.0, 1e-8)?)
}
