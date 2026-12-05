//! A safe wrapper around `llama_model_params`.

use crate::context::params::LlamaContextParams;
#[cfg(feature = "common")]
use crate::llama_backend::LlamaBackend;
use crate::model::params::kv_overrides::KvOverrides;
use crate::LlamaCppError;
use std::ffi::{c_char, c_void, CStr};
use std::fmt::{Debug, Formatter};
use std::pin::Pin;
use std::ptr::null;

pub mod kv_overrides;

/// Result of [`LlamaModelParams::fit_params`], containing the fitted context size.
#[cfg(feature = "common")]
#[derive(Debug, Clone)]
pub struct FitResult {
    /// The context size after fitting (may have been reduced from the requested value).
    pub n_ctx: u32,
}

/// Error returned by [`LlamaModelParams::fit_params`].
#[cfg(feature = "common")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum FitError {
    /// Could not find allocations that are projected to fit available memory.
    #[error("could not find allocations that fit available memory")]
    Failure,
    /// A hard error occurred during fitting (e.g. model not found at the specified path).
    #[error("hard error during parameter fitting")]
    Error,
}

/// Estimated memory use and currently available memory for one device.
///
/// Results returned by [`LlamaModelParams::device_memory_data`] contain the model's accelerator
/// devices first and always end with the host/CPU entry.
#[cfg(feature = "common")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceMemoryData {
    /// Total memory reported by the device.
    pub total: i64,
    /// Free memory reported by the device.
    pub free: i64,
    /// Memory required for model weights.
    pub model: u64,
    /// Memory required for the context, including the KV cache.
    pub context: u64,
    /// Memory required for temporary compute buffers.
    pub compute: u64,
    /// The device's index in ggml's device registry (as `with_devices` takes it), or `None` for
    /// the host entry and for a device outside the registry (a tensor-parallel meta device).
    pub device_index: Option<usize>,
}

/// A tensor override named a buffer type no registered device provides.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("unknown tensor buffer type {0:?}")]
pub struct UnknownBufferTypeError(pub String);

/// Error returned by [`LlamaModelParams::device_memory_data`].
#[cfg(feature = "common")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum DeviceMemoryDataError {
    /// The native estimator rejected an argument or produced more entries than supported.
    #[error("invalid argument or insufficient output capacity for memory estimate")]
    InvalidArgument,
    /// The native estimator failed while loading model metadata or creating the dry-run context.
    #[error("failed to estimate device memory usage")]
    EstimationFailed,
    /// A tensor override places weights in a non-host buffer of a device the model does not
    /// use. The estimate counts only the model's devices, so it would leave those weights out.
    #[error("a tensor override uses a device outside the model's devices")]
    OverrideOutsideModelDevices,
}

/// Error returned by [`LlamaModelParams::model_devices`].
#[cfg(feature = "common")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ModelDevicesError {
    /// The model path contained a NUL byte, or llama.cpp reported more devices than supported.
    #[error("invalid argument or insufficient output capacity for the model's devices")]
    InvalidArgument,
    /// llama.cpp could not load the model's vocabulary.
    #[error("failed to load the model to select its devices")]
    LoadFailed,
}

#[allow(clippy::cast_possible_wrap)]
#[allow(clippy::cast_possible_truncation)]
const LLAMA_SPLIT_MODE_NONE: i8 = llama_cpp_sys_2::LLAMA_SPLIT_MODE_NONE as i8;
#[allow(clippy::cast_possible_wrap)]
#[allow(clippy::cast_possible_truncation)]
const LLAMA_SPLIT_MODE_LAYER: i8 = llama_cpp_sys_2::LLAMA_SPLIT_MODE_LAYER as i8;
#[allow(clippy::cast_possible_wrap)]
#[allow(clippy::cast_possible_truncation)]
const LLAMA_SPLIT_MODE_ROW: i8 = llama_cpp_sys_2::LLAMA_SPLIT_MODE_ROW as i8;
#[allow(clippy::cast_possible_wrap)]
#[allow(clippy::cast_possible_truncation)]
const LLAMA_SPLIT_MODE_TENSOR: i8 = llama_cpp_sys_2::LLAMA_SPLIT_MODE_TENSOR as i8;

/// A rusty wrapper around `llama_split_mode`.
#[repr(i8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum LlamaSplitMode {
    /// Single GPU
    None = LLAMA_SPLIT_MODE_NONE,
    /// Split layers and KV across GPUs
    Layer = LLAMA_SPLIT_MODE_LAYER,
    /// Split layers and KV across GPUs, use tensor parallelism if supported
    Row = LLAMA_SPLIT_MODE_ROW,
    /// Experimental tensor parallelism across GPUs
    Tensor = LLAMA_SPLIT_MODE_TENSOR,
}

/// An error that occurs when unknown split mode is encountered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LlamaSplitModeParseError(pub i32);

/// Create a `LlamaSplitMode` from a `i32`.
///
/// # Errors
/// Returns `LlamaSplitModeParseError` if the value does not correspond to a valid `LlamaSplitMode`.
impl TryFrom<i32> for LlamaSplitMode {
    type Error = LlamaSplitModeParseError;

    fn try_from(value: i32) -> Result<Self, Self::Error> {
        let i8_value = value
            .try_into()
            .map_err(|_| LlamaSplitModeParseError(value))?;
        match i8_value {
            LLAMA_SPLIT_MODE_NONE => Ok(Self::None),
            LLAMA_SPLIT_MODE_LAYER => Ok(Self::Layer),
            LLAMA_SPLIT_MODE_ROW => Ok(Self::Row),
            LLAMA_SPLIT_MODE_TENSOR => Ok(Self::Tensor),
            _ => Err(LlamaSplitModeParseError(value)),
        }
    }
}

/// Create a `LlamaSplitMode` from a `u32`.
///
/// # Errors
/// Returns `LlamaSplitModeParseError` if the value does not correspond to a valid `LlamaSplitMode`.
impl TryFrom<u32> for LlamaSplitMode {
    type Error = LlamaSplitModeParseError;

    fn try_from(value: u32) -> Result<Self, Self::Error> {
        let i8_value = value
            .try_into()
            .map_err(|_| LlamaSplitModeParseError(value.try_into().unwrap_or(i32::MAX)))?;
        match i8_value {
            LLAMA_SPLIT_MODE_NONE => Ok(Self::None),
            LLAMA_SPLIT_MODE_LAYER => Ok(Self::Layer),
            LLAMA_SPLIT_MODE_ROW => Ok(Self::Row),
            LLAMA_SPLIT_MODE_TENSOR => Ok(Self::Tensor),
            _ => Err(LlamaSplitModeParseError(
                value.try_into().unwrap_or(i32::MAX),
            )),
        }
    }
}

/// Create a `i32` from a `LlamaSplitMode`.
impl From<LlamaSplitMode> for i32 {
    fn from(value: LlamaSplitMode) -> Self {
        match value {
            LlamaSplitMode::None => LLAMA_SPLIT_MODE_NONE.into(),
            LlamaSplitMode::Layer => LLAMA_SPLIT_MODE_LAYER.into(),
            LlamaSplitMode::Row => LLAMA_SPLIT_MODE_ROW.into(),
            LlamaSplitMode::Tensor => LLAMA_SPLIT_MODE_TENSOR.into(),
        }
    }
}

/// Create a `u32` from a `LlamaSplitMode`.
impl From<LlamaSplitMode> for u32 {
    fn from(value: LlamaSplitMode) -> Self {
        match value {
            LlamaSplitMode::None => LLAMA_SPLIT_MODE_NONE as u32,
            LlamaSplitMode::Layer => LLAMA_SPLIT_MODE_LAYER as u32,
            LlamaSplitMode::Row => LLAMA_SPLIT_MODE_ROW as u32,
            LlamaSplitMode::Tensor => LLAMA_SPLIT_MODE_TENSOR as u32,
        }
    }
}

/// The default split mode is `Layer` in llama.cpp.
impl Default for LlamaSplitMode {
    fn default() -> Self {
        LlamaSplitMode::Layer
    }
}

/// The maximum number of devices supported.
///
/// The real maximum number of devices is the lesser one of this value and the value returned by
/// `llama_cpp_2::max_devices()`.
pub const LLAMA_CPP_MAX_DEVICES: usize = 16;

/// How llama.cpp loads the model weights (`enum llama_load_mode`).
///
/// Replaces the former independent `use_mmap`/`use_mlock` flags
/// (`args: refactor mlock/mmap/directio into load-mode`, #20834).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum LlamaLoadMode {
    /// Let llama.cpp pick based on device capabilities (usually mmap).
    #[default]
    Auto,
    /// Read the weights into memory, no mmap or mlock.
    None,
    /// Memory-map the model file.
    Mmap,
    /// Read the weights and lock them in RAM.
    Mlock,
    /// Memory-map the model file and lock it in RAM.
    MmapMlock,
    /// Use direct I/O if available.
    DirectIo,
}

/// An error that occurs when an unknown load mode is encountered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LlamaLoadModeParseError(pub i32);

impl TryFrom<llama_cpp_sys_2::llama_load_mode> for LlamaLoadMode {
    type Error = LlamaLoadModeParseError;

    fn try_from(value: llama_cpp_sys_2::llama_load_mode) -> Result<Self, Self::Error> {
        match value {
            llama_cpp_sys_2::LLAMA_LOAD_MODE_AUTO => Ok(Self::Auto),
            llama_cpp_sys_2::LLAMA_LOAD_MODE_NONE => Ok(Self::None),
            llama_cpp_sys_2::LLAMA_LOAD_MODE_MMAP => Ok(Self::Mmap),
            llama_cpp_sys_2::LLAMA_LOAD_MODE_MLOCK => Ok(Self::Mlock),
            llama_cpp_sys_2::LLAMA_LOAD_MODE_MMAP_MLOCK => Ok(Self::MmapMlock),
            llama_cpp_sys_2::LLAMA_LOAD_MODE_DIRECT_IO => Ok(Self::DirectIo),
            #[allow(clippy::useless_conversion)]
            other => Err(LlamaLoadModeParseError(
                i32::try_from(other).unwrap_or(i32::MAX),
            )),
        }
    }
}

impl From<LlamaLoadMode> for llama_cpp_sys_2::llama_load_mode {
    fn from(value: LlamaLoadMode) -> Self {
        match value {
            LlamaLoadMode::Auto => llama_cpp_sys_2::LLAMA_LOAD_MODE_AUTO,
            LlamaLoadMode::None => llama_cpp_sys_2::LLAMA_LOAD_MODE_NONE,
            LlamaLoadMode::Mmap => llama_cpp_sys_2::LLAMA_LOAD_MODE_MMAP,
            LlamaLoadMode::Mlock => llama_cpp_sys_2::LLAMA_LOAD_MODE_MLOCK,
            LlamaLoadMode::MmapMlock => llama_cpp_sys_2::LLAMA_LOAD_MODE_MMAP_MLOCK,
            LlamaLoadMode::DirectIo => llama_cpp_sys_2::LLAMA_LOAD_MODE_DIRECT_IO,
        }
    }
}

/// Each registered device's default buffer type with its name. ggml's device registry owns
/// both for the life of the process.
fn tensor_buffer_types(
) -> impl Iterator<Item = (&'static CStr, llama_cpp_sys_2::ggml_backend_buffer_type_t)> {
    (0..unsafe { llama_cpp_sys_2::ggml_backend_dev_count() }).filter_map(|index| unsafe {
        let device = llama_cpp_sys_2::ggml_backend_dev_get(index);
        let buffer = llama_cpp_sys_2::ggml_backend_dev_buffer_type(device);
        if buffer.is_null() {
            return None;
        }
        Some((
            CStr::from_ptr(llama_cpp_sys_2::ggml_backend_buft_name(buffer)),
            buffer,
        ))
    })
}

/// A safe wrapper around `llama_model_params`.
#[allow(clippy::module_name_repetitions)]
pub struct LlamaModelParams {
    pub(crate) params: llama_cpp_sys_2::llama_model_params,
    kv_overrides: Vec<llama_cpp_sys_2::llama_model_kv_override>,
    /// The patterns `buft_overrides` points into.
    owned_override_patterns: Vec<std::ffi::CString>,
    buft_overrides: Vec<llama_cpp_sys_2::llama_model_tensor_buft_override>,
    /// Null-terminated, so one slot more than the devices it can name.
    devices: Pin<Box<[llama_cpp_sys_2::ggml_backend_dev_t; LLAMA_CPP_MAX_DEVICES + 1]>>,
    tensor_split: Vec<f32>,
    progress_callback: Option<Box<dyn FnMut(f32) -> bool>>,
}

impl Debug for LlamaModelParams {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LlamaModelParams")
            .field("n_gpu_layers", &self.params.n_gpu_layers)
            .field("main_gpu", &self.params.main_gpu)
            .field("vocab_only", &self.params.vocab_only)
            .field("load_mode", &self.load_mode())
            .field("split_mode", &self.split_mode())
            .field("devices", &self.devices)
            .field("kv_overrides", &"vec of kv_overrides")
            .finish()
    }
}

impl LlamaModelParams {
    /// See [`KvOverrides`]
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use llama_cpp_2::model::params::LlamaModelParams;
    /// let params = Box::pin(LlamaModelParams::default());
    /// let kv_overrides = params.kv_overrides();
    /// let count = kv_overrides.into_iter().count();
    /// assert_eq!(count, 0);
    /// ```
    #[must_use]
    pub fn kv_overrides<'a>(&'a self) -> KvOverrides<'a> {
        KvOverrides::new(self)
    }

    /// Appends a key-value override to the model parameters. It must be pinned as this creates a self-referential struct.
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use std::ffi::{CStr, CString};
    /// use std::pin::pin;
    /// # use llama_cpp_2::model::params::LlamaModelParams;
    /// # use llama_cpp_2::model::params::kv_overrides::ParamOverrideValue;
    /// let mut params = pin!(LlamaModelParams::default());
    /// let key = CString::new("key").expect("CString::new failed");
    /// params.as_mut().append_kv_override(&key, ParamOverrideValue::Int(50));
    ///
    /// let kv_overrides = params.kv_overrides().into_iter().collect::<Vec<_>>();
    /// assert_eq!(kv_overrides.len(), 1);
    ///
    /// let (k, v) = &kv_overrides[0];
    /// assert_eq!(v, &ParamOverrideValue::Int(50));
    ///
    /// assert_eq!(k.to_bytes(), b"key", "expected key to be 'key', was {:?}", k);
    /// ```
    #[allow(clippy::missing_panics_doc)] // panics are just to enforce internal invariants, not user errors
    pub fn append_kv_override(
        mut self: Pin<&mut Self>,
        key: &CStr,
        value: kv_overrides::ParamOverrideValue,
    ) {
        let kv_override = self
            .kv_overrides
            .last_mut()
            .expect("kv_overrides did not have a next allocated");

        assert_eq!(kv_override.key[0], 0, "last kv_override was not empty");

        // There should be some way to do this without iterating over everything.
        for (i, &c) in key.to_bytes_with_nul().iter().enumerate() {
            kv_override.key[i] = c_char::try_from(c).expect("invalid character in key");
        }

        kv_override.tag = value.tag();
        kv_override.__bindgen_anon_1 = value.value();

        // set to null pointer for panic safety (as push may move the vector, invalidating the pointer)
        self.params.kv_overrides = null();

        // push the next one to ensure we maintain the iterator invariant of ending with a 0
        self.kv_overrides
            .push(llama_cpp_sys_2::llama_model_kv_override {
                key: [0; 128],
                tag: 0,
                __bindgen_anon_1: llama_cpp_sys_2::llama_model_kv_override__bindgen_ty_1 {
                    val_i64: 0,
                },
            });

        // set the pointer to the (potentially) new vector
        self.params.kv_overrides = self.kv_overrides.as_ptr();

        eprintln!("saved ptr: {:?}", self.params.kv_overrides);
    }
}

impl LlamaModelParams {
    /// The buffer type names a tensor override can use: each registered device's default
    /// buffer type, as llama.cpp's `--override-tensor` accepts them (for example `CPU`,
    /// `Vulkan0`).
    #[must_use]
    pub fn tensor_buffer_type_names() -> Vec<String> {
        tensor_buffer_types()
            .map(|(name, _)| name.to_string_lossy().into_owned())
            .collect()
    }

    /// Appends an override that places tensors matching `pattern` in the buffer type named
    /// `buffer_name` (see [`tensor_buffer_type_names`](Self::tensor_buffer_type_names)).
    /// Overrides are matched in order; the first match wins. The parameters own a copy of the
    /// pattern.
    ///
    /// # Errors
    /// Returns [`UnknownBufferTypeError`] when no registered device provides `buffer_name`.
    pub fn add_tensor_buffer_override(
        mut self: Pin<&mut Self>,
        pattern: &CStr,
        buffer_name: &str,
    ) -> Result<(), UnknownBufferTypeError> {
        let buffer = tensor_buffer_types()
            .find_map(|(name, buffer)| {
                (name.to_bytes() == buffer_name.as_bytes()).then_some(buffer)
            })
            .ok_or_else(|| UnknownBufferTypeError(buffer_name.to_owned()))?;
        let pattern = pattern.to_owned();
        let pattern_ptr = pattern.as_ptr();
        self.owned_override_patterns.push(pattern);
        self.append_buffer_override(pattern_ptr, buffer);
        Ok(())
    }

    /// Each override's tensor pattern and buffer type name, in order.
    #[must_use]
    pub fn tensor_buffer_overrides(&self) -> Vec<(String, String)> {
        self.buft_overrides
            .iter()
            .take_while(|entry| !entry.pattern.is_null())
            .map(|entry| {
                // SAFETY: see `tensor_buft_override_patterns`; buffer type names are owned by
                // ggml's device registry for the life of the process.
                let pattern = unsafe { CStr::from_ptr(entry.pattern) };
                let buffer =
                    unsafe { CStr::from_ptr(llama_cpp_sys_2::ggml_backend_buft_name(entry.buft)) };
                (
                    pattern.to_string_lossy().into_owned(),
                    buffer.to_string_lossy().into_owned(),
                )
            })
            .collect()
    }

    /// Adds buffer type overides to move all mixture-of-experts layers to CPU.
    pub fn add_cpu_moe_override(self: Pin<&mut Self>) {
        self.add_cpu_buft_override(c"\\.ffn_(up|down|gate)_(ch|)exps");
    }

    /// Appends a buffer type override to the model parameters, to move layers matching pattern to CPU.
    /// The parameters own a copy of the pattern.
    pub fn add_cpu_buft_override(mut self: Pin<&mut Self>, key: &CStr) {
        let buffer = unsafe { llama_cpp_sys_2::ggml_backend_cpu_buffer_type() };
        let pattern = key.to_owned();
        // The `CString`'s heap buffer does not move when the vector holding it grows.
        let pattern_ptr = pattern.as_ptr();
        self.owned_override_patterns.push(pattern);
        self.append_buffer_override(pattern_ptr, buffer);
    }

    /// Writes an override into the list's null terminator and keeps the list terminated.
    fn append_buffer_override(
        &mut self,
        pattern: *const c_char,
        buffer: llama_cpp_sys_2::ggml_backend_buffer_type_t,
    ) {
        // `fit_params` sizes the list to llama.cpp's maximum, so the terminator is not
        // necessarily the last entry.
        let index = self
            .buft_overrides
            .iter()
            .position(|entry| entry.pattern.is_null())
            .expect("missing override terminator");
        self.buft_overrides[index] = llama_cpp_sys_2::llama_model_tensor_buft_override {
            pattern,
            buft: buffer,
        };
        if index + 1 == self.buft_overrides.len() {
            // Clear the native pointer before a push that may move the allocation.
            self.params.tensor_buft_overrides = null();
            self.buft_overrides
                .push(llama_cpp_sys_2::llama_model_tensor_buft_override {
                    pattern: null(),
                    buft: std::ptr::null_mut(),
                });
        }
        self.params.tensor_buft_overrides = self.buft_overrides.as_ptr();
    }

    /// Returns the tensor-name patterns of the buffer-type overrides currently set on these
    /// parameters, in order.
    ///
    /// This is the read-only counterpart to [`add_cpu_buft_override`](Self::add_cpu_buft_override)
    /// and [`add_cpu_moe_override`](Self::add_cpu_moe_override). After
    /// [`fit_params`](Self::fit_params) it reflects the overrides the auto-fit chose — for example
    /// the routed-expert tensors (`blk.<N>.ffn_(up|down|gate_up|gate)_(ch|)exps`) a
    /// mixture-of-experts fit assigns to the CPU buffer type to make the model fit. Returns an empty
    /// vector when no overrides are set. The trailing null-terminator entry the override list
    /// carries is skipped; only entries with a non-null pattern are returned.
    #[must_use]
    pub fn tensor_buft_override_patterns(&self) -> Vec<String> {
        self.buft_overrides
            .iter()
            .filter(|o| !o.pattern.is_null())
            .map(|o| {
                // SAFETY: a non-null `pattern` is a NUL-terminated C string. For fit-produced
                // overrides it points into process-lifetime function-local `static` storage in
                // llama.cpp's `common/fit.cpp`. Overrides added through these parameters point
                // into `owned_override_patterns`, which lives as long as the parameters.
                unsafe { CStr::from_ptr(o.pattern) }
                    .to_string_lossy()
                    .into_owned()
            })
            .collect()
    }
}

#[cfg(feature = "common")]
impl LlamaModelParams {
    /// Automatically fit model parameters to available device memory.
    ///
    /// Wraps llama.cpp's `common_fit_params` (libcommon), which determines optimal `n_gpu_layers`,
    /// `tensor_split`, and `tensor_buft_overrides` based on available VRAM. On success
    /// the model and context params are updated in place.
    ///
    /// # Requirements
    ///
    /// Per the C API docstring, only parameters that still hold their default value
    /// are modified. In practice this means:
    /// - `n_gpu_layers` must be at its default (`-1`). Do not call
    ///   [`with_n_gpu_layers`](Self::with_n_gpu_layers) before this.
    /// - No `tensor_buft_overrides` may be set. Do not call
    ///   [`add_cpu_buft_override`](Self::add_cpu_buft_override) or
    ///   [`add_cpu_moe_override`](Self::add_cpu_moe_override) before this.
    /// - No tensor split may be set. A split from
    ///   [`with_tensor_split`](Self::with_tensor_split) is discarded and replaced by the fitted one.
    /// - `cparams.n_ctx` is only auto-selected if it is `0`; otherwise it is left alone.
    ///
    /// # Arguments
    ///
    /// - `model_path` — path to the GGUF model file.
    /// - `cparams` — context parameters; `n_ctx` may be modified (see above).
    /// - `margins` — memory margin per device in bytes. Must have at least
    ///   `llama_max_devices()` elements.
    /// - `n_ctx_min` — minimum context size to preserve when reducing memory usage.
    /// - `log_level` — minimum log level for fitting output; lower levels are routed
    ///   to the debug log.
    ///
    /// # Thread safety
    ///
    /// This function is **not** thread safe: the underlying C call mutates the global
    /// llama logger state.
    ///
    /// # Errors
    ///
    /// Returns [`FitError::Failure`] if no fitting allocation could be found, or
    /// [`FitError::Error`] on a hard error (e.g. the model file could not be read).
    pub fn fit_params(
        mut self: Pin<&mut Self>,
        model_path: &CStr,
        cparams: &mut LlamaContextParams,
        margins: &mut [usize],
        n_ctx_min: u32,
        log_level: llama_cpp_sys_2::ggml_log_level,
    ) -> Result<FitResult, FitError> {
        let max_devices = unsafe { llama_cpp_sys_2::llama_max_devices() };
        let max_buft = unsafe { llama_cpp_sys_2::llama_max_tensor_buft_overrides() };

        // Allocate tensor_split output buffer.
        self.tensor_split.clear();
        self.tensor_split.resize(max_devices, 0.0);

        // Reset and resize buft_overrides for fit output (null-terminated).
        self.buft_overrides.clear();
        self.buft_overrides.resize(
            max_buft + 1,
            llama_cpp_sys_2::llama_model_tensor_buft_override {
                pattern: std::ptr::null(),
                buft: std::ptr::null_mut(),
            },
        );

        // Clear pointers before the call — fit writes directly into the buffers above.
        self.params.tensor_split = null::<f32>();
        self.params.tensor_buft_overrides = null();

        let status = unsafe {
            llama_cpp_sys_2::llama_rs_fit_params(
                model_path.as_ptr(),
                &raw mut self.params,
                &raw mut cparams.context_params,
                self.tensor_split.as_mut_ptr(),
                self.buft_overrides.as_mut_ptr(),
                margins.as_mut_ptr(),
                n_ctx_min,
                std::ptr::null_mut(),
                log_level,
            )
        };

        // llama_rs_fit_params returns common_params_fit_status: 0 = success, 1 = failure, 2 = error.
        match status {
            0 => {}
            1 => return Err(FitError::Failure),
            _ => return Err(FitError::Error),
        }

        // `common_fit_params` points the params at the buffers above only when it changed
        // the placement; otherwise they stay null, as llama.cpp's defaults.
        Ok(FitResult {
            n_ctx: cparams.context_params.n_ctx,
        })
    }

    /// Estimate model, context, and compute-buffer memory per device without allocating them.
    ///
    /// The returned vector contains the model's accelerator devices in llama.cpp's device order,
    /// followed by a host/CPU entry. This performs a metadata-only model load and reserves a
    /// compute graph, so it is substantially more expensive than querying live free memory.
    ///
    /// # Thread safety
    ///
    /// This function is **not** thread safe: the underlying C++ call temporarily changes the
    /// global llama logger.
    ///
    /// # Errors
    ///
    /// Returns an error if the model metadata cannot be loaded, the dry-run context cannot be
    /// created, llama.cpp reports more devices than its advertised maximum, or a tensor override
    /// uses a device outside the model's devices.
    pub fn device_memory_data(
        &self,
        _: &LlamaBackend,
        model_path: &CStr,
        cparams: &LlamaContextParams,
        log_level: llama_cpp_sys_2::ggml_log_level,
    ) -> Result<Vec<DeviceMemoryData>, DeviceMemoryDataError> {
        let capacity = unsafe { llama_cpp_sys_2::llama_max_devices() } + 1;
        let mut raw = vec![
            llama_cpp_sys_2::llama_rs_device_memory_data {
                total: 0,
                free: 0,
                model: 0,
                context: 0,
                compute: 0,
                device_index: -1,
            };
            capacity
        ];
        let mut count = 0;

        let status = unsafe {
            llama_cpp_sys_2::llama_rs_get_device_memory_data(
                model_path.as_ptr(),
                &raw const self.params,
                &raw const cparams.context_params,
                raw.as_mut_ptr(),
                raw.len(),
                &raw mut count,
                log_level,
            )
        };

        if status == llama_cpp_sys_2::LLAMA_RS_STATUS_INVALID_ARGUMENT {
            return Err(DeviceMemoryDataError::InvalidArgument);
        }
        if status == llama_cpp_sys_2::LLAMA_RS_STATUS_OVERRIDE_OUTSIDE_MODEL_DEVICES {
            return Err(DeviceMemoryDataError::OverrideOutsideModelDevices);
        }
        if status != llama_cpp_sys_2::LLAMA_RS_STATUS_OK {
            return Err(DeviceMemoryDataError::EstimationFailed);
        }
        if count > raw.len() {
            return Err(DeviceMemoryDataError::InvalidArgument);
        }

        raw.truncate(count);
        Ok(raw
            .into_iter()
            .map(|data| DeviceMemoryData {
                total: data.total,
                free: data.free,
                model: data.model,
                context: data.context,
                compute: data.compute,
                device_index: usize::try_from(data.device_index).ok(),
            })
            .collect())
    }

    /// The devices llama.cpp selects for the model with these parameters, as indices in ggml's
    /// device registry, in the model's device order: the order of
    /// [`device_memory_data`](Self::device_memory_data)'s entries and of
    /// [`fit_params`](Self::fit_params)' margins. `None` marks a device outside the registry (a
    /// tensor-parallel meta device). Empty when the model stays on the CPU.
    ///
    /// Loads only the vocabulary, which is much cheaper than a memory estimate.
    ///
    /// # Thread safety
    ///
    /// Not thread safe: it temporarily changes the global llama logger.
    ///
    /// # Errors
    ///
    /// Returns an error if llama.cpp cannot load the model's vocabulary.
    pub fn model_devices(
        &self,
        _: &LlamaBackend,
        model_path: &CStr,
        log_level: llama_cpp_sys_2::ggml_log_level,
    ) -> Result<Vec<Option<usize>>, ModelDevicesError> {
        let mut raw = vec![-1_i32; unsafe { llama_cpp_sys_2::llama_max_devices() }];
        let mut count = 0;
        let status = unsafe {
            llama_cpp_sys_2::llama_rs_model_devices(
                model_path.as_ptr(),
                &raw const self.params,
                raw.as_mut_ptr(),
                raw.len(),
                &raw mut count,
                log_level,
            )
        };
        if status == llama_cpp_sys_2::LLAMA_RS_STATUS_INVALID_ARGUMENT || count > raw.len() {
            return Err(ModelDevicesError::InvalidArgument);
        }
        if status != llama_cpp_sys_2::LLAMA_RS_STATUS_OK {
            return Err(ModelDevicesError::LoadFailed);
        }
        raw.truncate(count);
        Ok(raw
            .into_iter()
            .map(|index| usize::try_from(index).ok())
            .collect())
    }
}

impl LlamaModelParams {
    /// Get the number of layers to offload to the GPU.
    #[must_use]
    pub fn n_gpu_layers(&self) -> i32 {
        self.params.n_gpu_layers
    }

    /// The GPU that is used for scratch and small tensors
    #[must_use]
    pub fn main_gpu(&self) -> i32 {
        self.params.main_gpu
    }

    /// only load the vocabulary, no weights
    #[must_use]
    pub fn vocab_only(&self) -> bool {
        self.params.vocab_only
    }

    /// How the model weights are loaded.
    ///
    /// # Errors
    /// Returns `LlamaLoadModeParseError` if llama.cpp stored an unknown mode.
    pub fn load_mode(&self) -> Result<LlamaLoadMode, LlamaLoadModeParseError> {
        LlamaLoadMode::try_from(self.params.load_mode)
    }

    /// get the split mode
    ///
    /// # Errors
    /// Returns `LlamaSplitModeParseError` if the unknown split mode is encountered.
    pub fn split_mode(&self) -> Result<LlamaSplitMode, LlamaSplitModeParseError> {
        LlamaSplitMode::try_from(self.params.split_mode)
    }

    /// get the devices
    #[must_use]
    pub fn devices(&self) -> Vec<usize> {
        let mut backend_devices = Vec::new();
        for i in 0..unsafe { llama_cpp_sys_2::ggml_backend_dev_count() } {
            let dev = unsafe { llama_cpp_sys_2::ggml_backend_dev_get(i) };
            backend_devices.push(dev);
        }
        let mut devices = Vec::new();
        for &dev in self.devices.iter() {
            if dev.is_null() {
                break;
            }
            if let Some((index, _)) = backend_devices
                .iter()
                .enumerate()
                .find(|&(_i, &d)| d == dev)
            {
                devices.push(index);
            }
        }
        devices
    }

    /// sets the number of gpu layers to offload to the GPU.
    /// ```
    /// # use llama_cpp_2::model::params::LlamaModelParams;
    /// let params = LlamaModelParams::default();
    /// let params = params.with_n_gpu_layers(1);
    /// assert_eq!(params.n_gpu_layers(), 1);
    /// ```
    #[must_use]
    pub fn with_n_gpu_layers(mut self, n_gpu_layers: u32) -> Self {
        // The only way this conversion can fail is if u32 overflows the i32 - in which case we set
        // to MAX
        let n_gpu_layers = i32::try_from(n_gpu_layers).unwrap_or(i32::MAX);
        self.params.n_gpu_layers = n_gpu_layers;
        self
    }

    /// Offloads all layers, explicitly.
    ///
    /// llama.cpp offloads all layers for any negative count, so this loads like the default
    /// (`-1`). The difference is for [`fit_params`](Self::fit_params), which only places layers
    /// when the count is still the default and refuses to override this one (`-ngl all` against
    /// `-ngl auto`).
    #[must_use]
    pub fn with_all_gpu_layers(mut self) -> Self {
        self.params.n_gpu_layers = -2;
        self
    }

    /// sets the main GPU
    ///
    /// To enable this option, you must set `split_mode` to `LlamaSplitMode::None` to enable single GPU mode.
    #[must_use]
    pub fn with_main_gpu(mut self, main_gpu: i32) -> Self {
        self.params.main_gpu = main_gpu;
        self
    }

    /// sets `vocab_only`
    #[must_use]
    pub fn with_vocab_only(mut self, vocab_only: bool) -> Self {
        self.params.vocab_only = vocab_only;
        self
    }

    /// Sets how the model weights are loaded.
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use llama_cpp_2::model::params::{LlamaLoadMode, LlamaModelParams};
    /// let params = LlamaModelParams::default().with_load_mode(LlamaLoadMode::MmapMlock);
    /// assert_eq!(params.load_mode(), Ok(LlamaLoadMode::MmapMlock));
    /// ```
    #[must_use]
    pub fn with_load_mode(mut self, load_mode: LlamaLoadMode) -> Self {
        self.params.load_mode = load_mode.into();
        self
    }

    /// sets `split_mode`
    #[must_use]
    pub fn with_split_mode(mut self, split_mode: LlamaSplitMode) -> Self {
        self.params.split_mode = split_mode.into();
        self
    }

    /// Sets each device's share of the model, parallel to
    /// [`with_devices`](Self::with_devices).
    ///
    /// Shares are relative, so they need not sum to one. An empty slice clears the split and
    /// restores llama.cpp's default, which distributes in proportion to free memory. The
    /// slice is padded with zeroes to `llama_max_devices()`, as the C API requires.
    ///
    /// The pointer handed to llama.cpp addresses the `Vec`'s heap buffer, not this struct, so
    /// it survives the moves that builder chaining performs.
    ///
    /// # Errors
    /// Returns `LlamaCppError::MaxDevicesExceeded` if `split` is longer than
    /// `llama_max_devices()`.
    pub fn with_tensor_split(mut self, split: &[f32]) -> Result<Self, LlamaCppError> {
        if split.is_empty() {
            self.tensor_split.clear();
            self.params.tensor_split = null::<f32>();
            return Ok(self);
        }
        let max_devices = crate::max_devices();
        if split.len() > max_devices {
            return Err(LlamaCppError::MaxDevicesExceeded(max_devices));
        }
        self.tensor_split.clear();
        self.tensor_split.extend_from_slice(split);
        self.tensor_split.resize(max_devices, 0.0);
        self.params.tensor_split = self.tensor_split.as_ptr();
        Ok(self)
    }

    /// Each device's share of the model, as last set by
    /// [`with_tensor_split`](Self::with_tensor_split). Empty when the split is llama.cpp's
    /// free-memory default.
    #[must_use]
    pub fn tensor_split(&self) -> &[f32] {
        &self.tensor_split
    }

    /// sets `devices`
    ///
    /// The devices are specified as indices that correspond to the ggml backend device indices.
    ///
    /// The maximum number of devices is 16.
    ///
    /// You don't need to specify CPU or ACCEL devices. An empty list selects no devices, so
    /// the model stays on the CPU (llama.cpp's `--device none`); leave `devices` unset for
    /// llama.cpp's own device selection.
    ///
    /// # Errors
    /// Returns `LlamaCppError::BackendDeviceNotFound` if any device index is invalid.
    pub fn with_devices(mut self, devices: &[usize]) -> Result<Self, LlamaCppError> {
        for dev in self.devices.iter_mut() {
            *dev = std::ptr::null_mut();
        }
        // Check device count
        let max_devices = crate::max_devices().min(LLAMA_CPP_MAX_DEVICES);
        if devices.len() > max_devices {
            return Err(LlamaCppError::MaxDevicesExceeded(max_devices));
        }
        for (i, &dev) in devices.iter().enumerate() {
            if dev >= unsafe { llama_cpp_sys_2::ggml_backend_dev_count() } {
                return Err(LlamaCppError::BackendDeviceNotFound(dev));
            }
            let backend_dev = unsafe { llama_cpp_sys_2::ggml_backend_dev_get(dev) };
            self.devices[i] = backend_dev;
        }
        // The slot after the last device stays null and terminates the list.
        self.params.devices = self.devices.as_mut_ptr();
        Ok(self)
    }

    /// Set `no_alloc`
    ///
    /// If this parameter is true, don't allocate memory for the tensor data
    ///
    /// You can't use `no_alloc` with mmap, so this also drops mmap from the
    /// load mode (`Auto`/`Mmap` become `None`, `MmapMlock` becomes `Mlock`).
    #[must_use]
    pub fn with_no_alloc(mut self, no_alloc: bool) -> Self {
        self.params.no_alloc = no_alloc;
        if no_alloc {
            let load_mode = match self.load_mode() {
                Ok(LlamaLoadMode::Auto | LlamaLoadMode::Mmap) => LlamaLoadMode::None,
                Ok(LlamaLoadMode::MmapMlock) => LlamaLoadMode::Mlock,
                Ok(other) => other,
                Err(_) => LlamaLoadMode::None,
            };
            self = self.with_load_mode(load_mode);
        }
        self
    }

    /// Get `no_alloc`
    ///
    /// If this parameter is true, don't allocate memory for the tensor data
    #[must_use]
    pub fn no_alloc(&self) -> bool {
        self.params.no_alloc
    }

    /// Sets whether to load bundled multi-token prediction (MTP) tensors.
    #[must_use]
    pub fn with_load_mtp(mut self, load_mtp: bool) -> Self {
        self.params.load_mtp = load_mtp;
        self
    }

    /// Returns whether bundled multi-token prediction (MTP) tensors are loaded.
    #[must_use]
    pub fn load_mtp(&self) -> bool {
        self.params.load_mtp
    }

    /// Sets a callback invoked during loading with progress in `0.0..=1.0`.
    /// Returning `false` aborts the load (it then fails with `NullResult`).
    #[must_use]
    pub fn with_progress_callback<F: FnMut(f32) -> bool + 'static>(mut self, callback: F) -> Self {
        unsafe extern "C" fn trampoline<F: FnMut(f32) -> bool>(
            progress: f32,
            user_data: *mut c_void,
        ) -> bool {
            let callback = unsafe { &mut *user_data.cast::<F>() };
            callback(progress)
        }

        let mut callback = Box::new(callback);
        self.params.progress_callback_user_data =
            std::ptr::from_mut(&mut *callback).cast::<c_void>();
        self.params.progress_callback = Some(trampoline::<F>);
        self.progress_callback = Some(callback);
        self
    }
}

/// Default parameters for `LlamaModel`. (as defined in llama.cpp by `llama_model_default_params`)
/// ```
/// # use llama_cpp_2::model::params::LlamaModelParams;
/// use llama_cpp_2::model::params::LlamaSplitMode;
/// let params = LlamaModelParams::default();
/// assert_eq!(params.n_gpu_layers(), -1, "n_gpu_layers should be -1");
/// assert_eq!(params.main_gpu(), 0, "main_gpu should be 0");
/// assert_eq!(params.vocab_only(), false, "vocab_only should be false");
/// use llama_cpp_2::model::params::LlamaLoadMode;
/// assert_eq!(params.load_mode(), Ok(LlamaLoadMode::Auto), "load_mode should be AUTO");
/// assert_eq!(params.split_mode(), Ok(LlamaSplitMode::Layer), "split_mode should be LAYER");
/// assert_eq!(params.devices().len(), 0, "devices should be empty");
/// assert_eq!(params.no_alloc(), false, "no_alloc should be false");
/// assert_eq!(params.load_mtp(), false, "load_mtp should be false");
/// ```
impl Default for LlamaModelParams {
    fn default() -> Self {
        let default_params = unsafe { llama_cpp_sys_2::llama_model_default_params() };
        LlamaModelParams {
            params: default_params,
            // push the next one to ensure we maintain the iterator invariant of ending with a 0
            kv_overrides: vec![llama_cpp_sys_2::llama_model_kv_override {
                key: [0; 128],
                tag: 0,
                __bindgen_anon_1: llama_cpp_sys_2::llama_model_kv_override__bindgen_ty_1 {
                    val_i64: 0,
                },
            }],
            owned_override_patterns: Vec::new(),
            buft_overrides: vec![llama_cpp_sys_2::llama_model_tensor_buft_override {
                pattern: std::ptr::null(),
                buft: std::ptr::null_mut(),
            }],
            devices: Box::pin([std::ptr::null_mut(); LLAMA_CPP_MAX_DEVICES + 1]),
            tensor_split: Vec::new(),
            progress_callback: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::kv_overrides::ParamOverrideValue;
    use super::{LlamaModelParams, LlamaSplitMode};
    use std::pin::pin;

    #[test]
    fn tensor_buft_override_patterns_empty_by_default() {
        // Fresh params carry only the null-terminator entry, so no patterns are reported.
        assert!(LlamaModelParams::default()
            .tensor_buft_override_patterns()
            .is_empty());
    }

    #[test]
    fn tensor_buft_override_patterns_reads_back_added_override() {
        // The getter is the read-only counterpart to the setter: the override added is reported and
        // the trailing null terminator is skipped. This mirrors how `fit_params` populates the same
        // buffer for the auto-fit's MoE expert offload (`add_cpu_moe_override` uses the same expert
        // tensor pattern shape the fit emits).
        let mut params = pin!(LlamaModelParams::default());
        params.as_mut().add_cpu_moe_override();
        assert_eq!(
            params.tensor_buft_override_patterns(),
            vec!["\\.ffn_(up|down|gate)_(ch|)exps".to_owned()],
        );
    }

    #[test]
    fn tensor_buft_override_appends_on_second_call() {
        // add_cpu_buft_override is documented as appending. After the first call the
        // vector is [filled, null-terminator]; writing the second override into the
        // terminator (then pushing a new one) is what keeps the list null-terminated.
        let mut params = pin!(LlamaModelParams::default());
        params
            .as_mut()
            .add_cpu_buft_override(c"blk\\.0\\.ffn_(up|down|gate)_(ch|)exps");
        params
            .as_mut()
            .add_cpu_buft_override(c"blk\\.1\\.ffn_(up|down|gate)_(ch|)exps");

        assert_eq!(
            params.tensor_buft_override_patterns(),
            vec![
                "blk\\.0\\.ffn_(up|down|gate)_(ch|)exps".to_owned(),
                "blk\\.1\\.ffn_(up|down|gate)_(ch|)exps".to_owned(),
            ],
        );
    }

    #[test]
    fn cpu_buft_override_owns_its_pattern() {
        let mut params = pin!(LlamaModelParams::default());
        {
            let pattern = std::ffi::CString::new("blk\\.7\\.").unwrap();
            params.as_mut().add_cpu_buft_override(&pattern);
        }
        assert_eq!(
            params.tensor_buft_override_patterns(),
            vec!["blk\\.7\\.".to_owned()]
        );
    }

    #[test]
    fn named_buffer_overrides_follow_cpu_overrides_in_order() {
        let mut params = pin!(LlamaModelParams::default());
        params.as_mut().add_cpu_buft_override(c"^output\\.weight$");
        params
            .as_mut()
            .add_tensor_buffer_override(c"^token_embd\\.weight$", "CPU")
            .expect("the CPU device is always registered");
        assert_eq!(
            params.tensor_buffer_overrides(),
            vec![
                ("^output\\.weight$".to_owned(), "CPU".to_owned()),
                ("^token_embd\\.weight$".to_owned(), "CPU".to_owned()),
            ]
        );
        assert!(LlamaModelParams::tensor_buffer_type_names().contains(&"CPU".to_owned()));
        assert_eq!(
            params
                .as_mut()
                .add_tensor_buffer_override(c"x", "NoSuchBuffer"),
            Err(super::UnknownBufferTypeError("NoSuchBuffer".to_owned()))
        );
    }

    #[test]
    fn all_gpu_layers_is_explicit() {
        let params = LlamaModelParams::default();
        assert_eq!(params.n_gpu_layers(), -1);
        assert_eq!(params.with_all_gpu_layers().n_gpu_layers(), -2);
    }

    #[test]
    fn kv_override_appends_on_second_call() {
        // Same [filled, null-terminator] layout as the buffer overrides: the second call has to
        // write into the terminator, not back into slot 0.
        let mut params = pin!(LlamaModelParams::default());
        params
            .as_mut()
            .append_kv_override(c"first", ParamOverrideValue::Int(1));
        params
            .as_mut()
            .append_kv_override(c"second", ParamOverrideValue::Int(2));

        let kv_overrides = params.kv_overrides().into_iter().collect::<Vec<_>>();
        assert_eq!(kv_overrides.len(), 2);
        assert_eq!(kv_overrides[0].0.to_bytes(), b"first");
        assert_eq!(kv_overrides[1].0.to_bytes(), b"second");
        assert_eq!(kv_overrides[1].1, ParamOverrideValue::Int(2));
    }

    #[test]
    fn tensor_split_round_trips_and_pads() {
        let max = crate::max_devices();
        let params = LlamaModelParams::default()
            .with_tensor_split(&[0.25, 0.75])
            .expect("two devices is under any max");
        assert_eq!(params.tensor_split().len(), max);
        assert_eq!(&params.tensor_split()[..2], &[0.25, 0.75]);
        assert!(params.tensor_split()[2..].iter().all(|share| *share == 0.0));

        // The pointer must survive the moves builder chaining performs.
        let params = params.with_n_gpu_layers(99);
        assert_eq!(&params.tensor_split()[..2], &[0.25, 0.75]);

        let cleared = params.with_tensor_split(&[]).expect("empty clears");
        assert!(cleared.tensor_split().is_empty());
    }

    #[test]
    fn tensor_split_rejects_more_devices_than_llama_supports() {
        let too_many = vec![1.0_f32; crate::max_devices() + 1];
        assert!(LlamaModelParams::default()
            .with_tensor_split(&too_many)
            .is_err());
    }

    #[test]
    fn an_empty_device_list_is_a_terminated_list_not_the_default_selection() {
        let params = LlamaModelParams::default();
        assert!(params.params.devices.is_null());
        let params = params.with_devices(&[]).expect("no devices is valid");
        assert!(!params.params.devices.is_null());
        // SAFETY: `with_devices` points `devices` at the params' own pinned array.
        assert!(unsafe { *params.params.devices }.is_null());
        assert!(params.devices().is_empty());
    }

    #[test]
    fn tensor_split_mode_round_trips() {
        assert_eq!(
            LlamaSplitMode::try_from(llama_cpp_sys_2::LLAMA_SPLIT_MODE_TENSOR),
            Ok(LlamaSplitMode::Tensor)
        );
        assert_eq!(
            u32::from(LlamaSplitMode::Tensor),
            llama_cpp_sys_2::LLAMA_SPLIT_MODE_TENSOR as u32
        );
        assert_eq!(
            i32::from(LlamaSplitMode::Tensor),
            llama_cpp_sys_2::LLAMA_SPLIT_MODE_TENSOR as i32
        );
    }

    #[test]
    fn load_mtp_round_trips() {
        let params = LlamaModelParams::default();
        assert!(!params.load_mtp());

        let params = params.with_load_mtp(true);
        assert!(params.load_mtp());

        let params = params.with_load_mtp(false);
        assert!(!params.load_mtp());
    }

    #[test]
    fn progress_callback_round_trips_and_can_abort() {
        use super::LlamaModelParams;
        use std::cell::Cell;
        use std::rc::Rc;

        let calls = Rc::new(Cell::new(0_u32));
        let counter = Rc::clone(&calls);
        let params = LlamaModelParams::default().with_progress_callback(move |_progress| {
            counter.set(counter.get() + 1);
            false
        });

        assert!(params.params.progress_callback.is_some());
        assert!(!params.params.progress_callback_user_data.is_null());

        let trampoline = params.params.progress_callback.unwrap();
        let user_data = params.params.progress_callback_user_data;
        let first = unsafe { trampoline(0.5, user_data) };
        let second = unsafe { trampoline(1.0, user_data) };

        assert!(!first && !second, "returning false signals an abort");
        assert_eq!(calls.get(), 2);
    }
}
