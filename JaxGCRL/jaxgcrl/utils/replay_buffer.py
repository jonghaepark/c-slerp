import functools
from typing import Generic, Tuple, TypeVar

import flax
import jax
import jax.numpy as jnp
import numpy as np
from brax.training.replay_buffers import ReplayBuffer
from brax.training.types import PRNGKey
from jax import flatten_util

# TODO: make only single type of Replay Buffer (for CRL and baselines)
Sample = TypeVar("Sample")


@flax.struct.dataclass
class ReplayBufferState:
    """Contains data related to a replay buffer."""

    data: jnp.ndarray
    insert_position: jnp.ndarray
    sample_position: jnp.ndarray
    current_size: jnp.ndarray
    key: PRNGKey


class QueueBase(ReplayBuffer[ReplayBufferState, Sample], Generic[Sample]):
    """Base class for limited-size FIFO reply buffers.

    Implements an `insert()` method which behaves like a limited-size queue.
    I.e. it adds samples to the end of the queue and, if necessary, removes the
    oldest samples form the queue in order to keep the maximum size within the
    specified limit.

    Derived classes must implement the `sample()` method.
    """

    def __init__(
        self,
        max_replay_size: int,
        dummy_data_sample: Sample,
        sample_batch_size: int,
        num_envs: int,
        episode_length: int,
    ):
        self._flatten_fn = jax.vmap(jax.vmap(lambda x: flatten_util.ravel_pytree(x)[0]))

        dummy_flatten, self._unflatten_fn = flatten_util.ravel_pytree(dummy_data_sample)
        self._unflatten_fn = jax.vmap(jax.vmap(self._unflatten_fn))
        data_size = len(dummy_flatten)

        self._data_shape = (max_replay_size, num_envs, data_size)
        self._data_dtype = dummy_flatten.dtype
        self._sample_batch_size = sample_batch_size
        self._size = 0
        self.num_envs = num_envs
        self.episode_length = episode_length

    def init(self, key: PRNGKey) -> ReplayBufferState:
        return ReplayBufferState(
            data=jnp.zeros(self._data_shape, self._data_dtype),
            sample_position=jnp.zeros((), jnp.int32),
            insert_position=jnp.zeros((), jnp.int32),
            current_size=jnp.zeros((), jnp.int32),
            key=key,
        )

    def check_can_insert(self, buffer_state, samples, shards):
        """Checks whether insert operation can be performed."""
        assert isinstance(shards, int), "This method should not be JITed."
        insert_size = jax.tree_util.tree_flatten(samples)[0][0].shape[0] // shards
        if self._data_shape[0] < insert_size:
            raise ValueError(
                "Trying to insert a batch of samples larger than the maximum replay"
                f" size. num_samples: {insert_size}, max replay size"
                f" {self._data_shape[0]}"
            )
        self._size = min(self._data_shape[0], self._size + insert_size)

    def insert_internal(self, buffer_state: ReplayBufferState, samples: Sample) -> ReplayBufferState:
        """Insert data in the replay buffer.

        Args:
          buffer_state: Buffer state
          samples: Sample to insert with a leading batch size.

        Returns:
          New buffer state.
        """
        if buffer_state.data.shape != self._data_shape:
            raise ValueError(
                f"buffer_state.data.shape ({buffer_state.data.shape}) "
                f"doesn't match the expected value ({self._data_shape})"
            )

        update = self._flatten_fn(samples)
        data = buffer_state.data

        # If needed, roll the buffer to make sure there's enough space to fit
        # `update` after the current position.
        position = buffer_state.insert_position
        roll = jnp.minimum(0, len(data) - position - len(update))
        data = jax.lax.cond(roll, lambda: jnp.roll(data, roll, axis=0), lambda: data)
        position = position + roll

        # Update the buffer and the control numbers.
        data = jax.lax.dynamic_update_slice_in_dim(data, update, position, axis=0)
        position = (position + len(update)) % (len(data) + 1)
        sample_position = jnp.maximum(0, buffer_state.sample_position + roll)

        return buffer_state.replace(
            data=data,
            insert_position=position,
            sample_position=sample_position,
        )

    def sample_internal(self, buffer_state: ReplayBufferState) -> Tuple[ReplayBufferState, Sample]:
        raise NotImplementedError(f"{self.__class__}.sample() is not implemented.")

    def size(self, buffer_state: ReplayBufferState) -> int:
        return (
            buffer_state.insert_position - buffer_state.sample_position
        )  # pytype: disable=bad-return-type  # jax-ndarray


class TrajectoryUniformSamplingQueue:
    """
    Base class for limited-size FIFO reply buffers.

    Implements an `insert()` method which behaves like a limited-size queue.
    I.e. it adds samples to the end of the queue and, if necessary, removes the
    oldest samples form the queue in order to keep the maximum size within the
    specified limit.

    Derived classes must implement the `sample()` method.
    """

    def __init__(
        self,
        max_replay_size: int,
        dummy_data_sample,
        sample_batch_size: int,
        num_envs: int,
        episode_length: int,
    ):
        self._flatten_fn = jax.vmap(jax.vmap(lambda x: flatten_util.ravel_pytree(x)[0]))
        dummy_flatten, self._unflatten_fn = flatten_util.ravel_pytree(dummy_data_sample)
        self._unflatten_fn = jax.vmap(jax.vmap(self._unflatten_fn))
        data_size = len(dummy_flatten)

        self._data_shape = (max_replay_size, num_envs, data_size)
        self._data_dtype = dummy_flatten.dtype
        self._sample_batch_size = sample_batch_size
        self._size = 0
        self.num_envs = num_envs
        self.episode_length = episode_length
        traj_flatten = flatten_util.ravel_pytree(
            dummy_data_sample._replace(
                extras={
                    **dummy_data_sample.extras,
                    "state_extras": {
                        **dummy_data_sample.extras["state_extras"],
                        "traj_id": jnp.ones_like(dummy_data_sample.extras["state_extras"]["traj_id"]),
                    },
                }
            )
        )[0]
        traj_id_positions = np.flatnonzero(np.asarray(traj_flatten != dummy_flatten))
        if len(traj_id_positions) != 1:
            raise ValueError("Failed to locate flattened traj_id position in replay buffer sample.")
        self._traj_id_flat_index = int(traj_id_positions[0])

    def init(self, key):
        return ReplayBufferState(
            data=jnp.zeros(self._data_shape, self._data_dtype),
            sample_position=jnp.zeros((), jnp.int32),
            insert_position=jnp.zeros((), jnp.int32),
            current_size=jnp.zeros((), jnp.int32),
            key=key,
        )

    def insert(self, buffer_state, samples):
        """Insert data into the replay buffer."""
        self.check_can_insert(buffer_state, samples, 1)
        return self.insert_internal(buffer_state, samples)

    def check_can_insert(self, buffer_state, samples, shards):
        """Checks whether insert operation can be performed."""
        assert isinstance(shards, int), "This method should not be JITed."
        insert_size = jax.tree_util.tree_flatten(samples)[0][0].shape[0] // shards
        if self._data_shape[0] < insert_size:
            raise ValueError(
                "Trying to insert a batch of samples larger than the maximum replay"
                f" size. num_samples: {insert_size}, max replay size"
                f" {self._data_shape[0]}"
            )
        self._size = min(self._data_shape[0], self._size + insert_size)

    def check_can_sample(self, buffer_state, shards):
        """Checks whether sampling can be performed. Do not JIT this method."""

    def insert_internal(self, buffer_state, samples):
        """Write a chunk into the ring without moving the existing rows.

        ``insert_position`` is the next physical write index, ``sample_position``
        is the oldest valid index, and ``current_size`` is the number of valid
        timesteps. Once the buffer is full, new rows overwrite the oldest in
        place. A roll used to slide the whole array forward so the valid range
        stayed a packed prefix; that copy was a second full buffer at the insert
        peak. Callers donate ``buffer_state`` so this scatter reuses it.
        """
        if buffer_state.data.shape != self._data_shape:
            raise ValueError(
                f"buffer_state.data.shape ({buffer_state.data.shape}) "
                f"doesn't match the expected value ({self._data_shape})"
            )

        update = self._flatten_fn(samples)  # Updates has shape (unroll_len, num_envs, self._data_shape[-1])
        data = buffer_state.data  # shape = (max_replay_size, num_envs, data_size)
        capacity = data.shape[0]
        n_new = update.shape[0]

        cursor = buffer_state.insert_position
        oldest = buffer_state.sample_position
        size = buffer_state.current_size

        time_idx = (cursor + jnp.arange(n_new, dtype=cursor.dtype)) % capacity
        data = data.at[time_idx].set(update)

        new_size = jnp.minimum(size + jnp.int32(n_new), jnp.int32(capacity))
        overwritten = size + jnp.int32(n_new) - new_size
        return buffer_state.replace(
            data=data,
            insert_position=(cursor + jnp.int32(n_new)) % jnp.int32(capacity),
            sample_position=(oldest + overwritten) % jnp.int32(capacity),
            current_size=new_size,
        )

    def sample(self, buffer_state):
        """Sample a batch of data."""
        self.check_can_sample(buffer_state, 1)
        return self.sample_internal(buffer_state)

    def sample_internal(self, buffer_state):
        if buffer_state.data.shape != self._data_shape:
            raise ValueError(
                f"Data shape expected by the replay buffer ({self._data_shape}) does "
                f"not match the shape of the buffer state ({buffer_state.data.shape})"
            )
        key, sample_key, shuffle_key = jax.random.split(buffer_state.key, 3)
        # Note: this is the number of envs to sample but it can be modified if there is OOM
        shape = self.num_envs

        # Sampling envs idxs
        envs_idxs = jax.random.choice(sample_key, jnp.arange(self.num_envs), shape=(shape,), replace=False)

        @functools.partial(jax.jit, static_argnames=("rows", "cols"))
        def create_matrix(rows, cols, min_val, max_val, rng_key):
            rng_key, subkey = jax.random.split(rng_key)
            start_values = jax.random.randint(subkey, shape=(rows,), minval=min_val, maxval=max_val)
            row_indices = jnp.arange(cols)
            matrix = start_values[:, jnp.newaxis] + row_indices
            return matrix

        @jax.jit
        def create_batch(arr_2d, indices):
            return jnp.take(arr_2d, indices, axis=0, mode="wrap")

        create_batch_vmaped = jax.vmap(create_batch, in_axes=(1, 0))

        # Logical starts are uniform over the valid timeline. Physical rows wrap
        # because insert no longer packs that timeline at the front of the array.
        logical = create_matrix(
            shape,
            self.episode_length,
            jnp.zeros((), buffer_state.current_size.dtype),
            buffer_state.current_size - self.episode_length,
            sample_key,
        )
        matrix = (buffer_state.sample_position + logical) % buffer_state.data.shape[0]

        """
        The function create_batch will be called for every envs_idxs of buffer_state.data and every row of matrix.
        Because every row of matrix has consecutive indices of self.episode_length, for every
        envs_idx of envs_idxs, we will sample a random self.episode_length length sequence from 
        buffer_state.data[:, envs_idx, :]. But I don't think the code ensures that this sequence 
        won't be across episodes?

        flatten_batch takes care of this
        """
        batch = create_batch_vmaped(buffer_state.data[:, envs_idxs, :], matrix)
        transitions = self._unflatten_fn(batch)
        return buffer_state.replace(key=key), transitions


    def sample_repeat(self, buffer_state, repetition_factor):
        """Sample env chunks where repeated samples come from the same traj_id."""
        self.check_can_sample(buffer_state, 1)
        if repetition_factor < 1:
            raise ValueError("repetition_factor must be >= 1")
        if self.num_envs % repetition_factor != 0:
            raise ValueError("num_envs must be divisible by repetition_factor")
        return self.sample_internal_repeat(buffer_state, repetition_factor)

    def sample_internal_repeat(self, buffer_state, repetition_factor):
        if buffer_state.data.shape != self._data_shape:
            raise ValueError(
                f"Data shape expected by the replay buffer ({self._data_shape}) does "
                f"not match the shape of the buffer state ({buffer_state.data.shape})"
            )

        key, env_key, anchor_key, repeat_key = jax.random.split(buffer_state.key, 4)
        capacity = buffer_state.data.shape[0]
        base_env_count = self.num_envs // repetition_factor
        start_max = buffer_state.current_size - self.episode_length

        envs_idxs = jax.random.choice(
            env_key,
            jnp.arange(self.num_envs),
            shape=(base_env_count,),
            replace=False,
        )

        # Starts below are logical (0 = oldest row); only traj_id is gathered in
        # that order so the categorical draw sees the same logits layout.
        logical_rows = (buffer_state.sample_position + jnp.arange(capacity)) % capacity
        traj_ids = buffer_state.data[
            logical_rows[:, jnp.newaxis], envs_idxs[jnp.newaxis, :], self._traj_id_flat_index
        ]
        anchor_starts = jax.random.randint(
            anchor_key,
            shape=(base_env_count,),
            minval=0,
            maxval=start_max,
        )
        anchor_traj_ids = traj_ids[anchor_starts, jnp.arange(base_env_count)]

        valid_start_mask = jnp.arange(capacity) < start_max

        candidate_mask = (
            (traj_ids == anchor_traj_ids[jnp.newaxis, :]) & valid_start_mask[:, jnp.newaxis]
        )
        candidate_logits = jnp.where(candidate_mask.T, 0.0, -1e10)

        repeat_keys = jax.random.split(repeat_key, base_env_count)

        def sample_starts(logits, rng):
            return jax.random.categorical(rng, logits, axis=-1, shape=(repetition_factor,))

        repeated_starts = jax.vmap(sample_starts)(candidate_logits, repeat_keys)
        repeated_envs = jnp.repeat(envs_idxs, repetition_factor)
        repeated_starts = jnp.reshape(repeated_starts, (-1,))

        row_indices = jnp.arange(self.episode_length)
        matrix = (
            buffer_state.sample_position + repeated_starts[:, jnp.newaxis] + row_indices
        ) % capacity

        @jax.jit
        def create_batch(arr_2d, indices):
            return jnp.take(arr_2d, indices, axis=0, mode="wrap")

        create_batch_vmaped = jax.vmap(create_batch, in_axes=(1, 0))
        batch = create_batch_vmaped(buffer_state.data[:, repeated_envs, :], matrix)
        transitions = self._unflatten_fn(batch)
        return buffer_state.replace(key=key), transitions

    def size(self, buffer_state: ReplayBufferState) -> int:
        return buffer_state.current_size
