from collections import defaultdict
import torch

class AttentionStore:
    def __init__(self):
        self.current = defaultdict(list)

class AttentionCaptureProcessor:

    def __init__(self, name, storage):
        self.name = name
        self.storage = storage
        self.current_step = 0

    def __call__(
        self,
        attn,
        hidden_states,
        encoder_hidden_states=None,
        attention_mask=None,
        temb=None,
        *args,
        **kwargs
    ):
        residual = hidden_states

        # Spatial normalization
        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(
                hidden_states, temb
            )

        input_ndim = hidden_states.ndim

        # Convert spatial input to sequence format
        if input_ndim == 4:
            batch_size, channels, height, width = hidden_states.shape

            hidden_states = hidden_states.view(
                batch_size, channels, height * width
            ).transpose(1, 2)

        batch_size, sequence_length, _ = hidden_states.shape

        # Prepare attention mask
        attention_mask = attn.prepare_attention_mask(
            attention_mask,
            sequence_length,
            batch_size
        )

        # Group normalization
        if attn.group_norm is not None:
            hidden_states = attn.group_norm(
                hidden_states.transpose(1, 2)
            ).transpose(1, 2)

        # Cross-attention
        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states
        elif attn.norm_cross:
            encoder_hidden_states = attn.norm_encoder_hidden_states(
                encoder_hidden_states
            )

        # Query, key and value projections
        query = attn.to_q(hidden_states)
        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)

        # Split into attention heads
        query = attn.head_to_batch_dim(query)
        key = attn.head_to_batch_dim(key)
        value = attn.head_to_batch_dim(value)

        # Calculate attention probabilities
        attention_probs = attn.get_attention_scores(
            query,
            key,
            attention_mask
        )

        # Capture cross-attention only
        if encoder_hidden_states is not hidden_states:
            heads = attn.heads

            # [batch, heads, spatial, tokens]
            attention_probs = attention_probs.reshape(
                batch_size, 
                heads,
                attention_probs.shape[-2],
                attention_probs.shape[-1]
            )

            # CFG: first batch = unconditional, second = conditional
            conditional_attention = attention_probs[1]

            # preserve individual heads
            # Store on CPU to avoid consuming GPU memory
            self.storage.current[self.name].append({
                "step": self.current_step,
                "attention": conditional_attention.detach().to(
                    device="cpu",
                    dtype=torch.float16
                )
            })

        # Calculate attention output
        hidden_states = torch.bmm(
            attention_probs.reshape(
                batch_size * attn.heads,
                attention_probs.shape[-2],
                attention_probs.shape[-1]
            ),
            value
        )

        hidden_states = attn.batch_to_head_dim(hidden_states)

        # Output projection
        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)

        # Restore spatial dimensions
        if input_ndim == 4:
            hidden_states = hidden_states.transpose(
                -1, -2
            ).reshape(
                batch_size, channels, height, width
            )

        if attn.residual_connection:
            hidden_states = hidden_states + residual

        hidden_states = hidden_states / attn.rescale_output_factor

        return hidden_states
