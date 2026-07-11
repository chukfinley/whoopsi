/* ============================================================================
 * decomp_gbdt_apply.c
 * Reconstructed traversal / apply for the Amazfit/Zepp on-device GBDT model
 * at flash 0x082df6b8 (GTS2 NEWTON_W_4.4.1.1.fw, byte-identical in GTR2 @0x082e143c).
 *
 * IDENTITY: this is the alg_activity_recognition GBDT (see GBDT_MODEL.md) --
 *           NOT the sleep stager.
 *
 * NOTE ON THE APPLY FUNCTION:
 *   The model .rodata block (0x082df461 name .. 0x082e1770 forest end) has ZERO
 *   materialised address references anywhere in the 4 MB image (verified by
 *   byte-exhaustive LE-word scan + Ghidra ReferenceManager + MOVW/MOVT decode).
 *   It is reached by the generic 'alg_register' loader (string "alg_register
 *   for %s failed!" @0x080b82e2) which walks the alg name/descriptor table by a
 *   link-time section base, so the literal forest pointer never appears in code.
 *   Therefore the *exact* compiled apply function cannot be pinned by xref.
 *
 *   HOWEVER the node format is fully self-describing (feature index + child ids
 *   live inside every node), so the traversal below is exact and was verified by
 *   walking all 69 trees from the raw bytes -- every split's children resolve and
 *   every tree has exactly 7 splits + 8 leaves (depth 3).
 * ========================================================================== */

#include <stdint.h>

/* ---- on-flash node record: 8 bytes ---------------------------------------- */
typedef struct {
    float    fval;   /* split: threshold ; leaf: leaf value (additive)        */
    uint32_t desc;   /* leaf  -> 0x000000FF                                    */
                     /* split -> (right<<16) | (left<<8) | feature_index       */
                     /* left/right are 1-based heap node ids within the tree   */
} gbdt_node_t;       /* record index of heap id n  ==  (n - 1)                 */

#define FOREST_BASE   ((const gbdt_node_t *)0x082df6b8u)
#define N_TREES       69
#define NODES_PER_TREE 15          /* 7 splits (ids 1..7) + 8 leaves (ids 8..15) */
#define LEAF_DESC     0x000000FFu

/* Walk one depth-3 tree, return its additive leaf contribution.
 * feat[] is the per-window feature vector (41 features, indices 0..40). */
static float gbdt_walk_tree(const gbdt_node_t *tree, const float *feat)
{
    uint32_t id = 1;                       /* heap root */
    for (;;) {
        const gbdt_node_t *n = &tree[id - 1];
        if (n->desc == LEAF_DESC)
            return n->fval;                /* reached a leaf */
        uint32_t fidx  = n->desc & 0xFF;
        uint32_t left  = (n->desc >> 8)  & 0xFF;
        uint32_t right = (n->desc >> 16) & 0xFF;
        /* observed firmware idiom: VCMP feat,thr ; branch on "less than".
         * left taken when feat < threshold, else right. */
        id = (feat[fidx] < n->fval) ? left : right;
    }
}

/* Sum the whole forest -> raw score(s).
 * Leaf values are log-odds-style increments (range ~ -2.30 .. +2.88).
 * For the multiclass activity model the 69 trees are grouped per class
 * (one-vs-rest / softmax rounds); accumulate per class then argmax.
 * Single-accumulator form shown; class grouping handled by the caller using
 * the per-tree class assignment (the first 7 trees carry the strong class
 * biases ~ -1.1..-1.8, the remainder are near-zero refinement rounds). */
float gbdt_forest_score(const float *feat)
{
    float score = 0.0f;
    for (uint32_t t = 0; t < N_TREES; ++t)
        score += gbdt_walk_tree(&FOREST_BASE[t * NODES_PER_TREE], feat);
    return score;
}

/* PRE-PROCESSING (flash 0x082df480 .. 0x082df6b8, BEFORE the trees):
 *   a header of per-feature standardisation parameters -- repeating float
 *   quartets {±a, 0, ±a, ±b, 1.0} plus 0x0000000F (=15) count markers and a
 *   0xC37F0000 (=-255.0) sentinel. Features are standardised/clipped with these
 *   before being fed to gbdt_walk_tree(). Exact transform = quantile/normaliser;
 *   recover by running with raw vs transformed feats if a Python port is needed.
 */
