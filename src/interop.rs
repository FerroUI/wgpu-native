//! Native-object interop for hosts that own native GPU objects (the ProGPU engine in FerroUI,
//! branch `progpu/wgpu-30` of FerroUI/wgpu-native).
//!
//! - **macOS & iOS (Metal)**: wrap a host `id<MTLDevice>` + `id<MTLCommandQueue>` and host
//!   `id<MTLTexture>` objects (window drawables and IOSurface-backed media frames).
//! - **Windows (Direct3D 12)**: query the adapter LUID and open an NT shared handle
//!   (`D3D11TextureNtHandle`) via `ID3D12Device::OpenSharedHandle`.
//! - **Linux & Android (Vulkan DMA-BUF)**: open a Vulkan device with the explicit-modifier
//!   DMA-BUF extensions, query the 16-byte device UUID, enumerate sampled DRM format/modifier
//!   pairs (`XR24`, `XB24`, `NV12`), and import DMA-BUF planes acquired from
//!   `VK_QUEUE_FAMILY_FOREIGN_EXT`.
//! - **Linux, Android & Windows (OpenGL ES)**: wrap a borrowed 2D GL texture name belonging to
//!   the device's GL context.

#[cfg(any(
    target_os = "macos",
    target_os = "ios",
    all(any(target_os = "linux", target_os = "android"), feature = "vulkan"),
))]
use crate::conv::map_device_descriptor;
#[cfg(any(
    target_os = "macos",
    target_os = "ios",
    all(windows, feature = "dx12"),
    all(any(target_os = "linux", target_os = "android"), feature = "vulkan"),
    all(
        any(target_os = "linux", target_os = "android", windows),
        feature = "gles"
    ),
))]
use crate::conv::map_texture_format;
#[cfg(any(
    target_os = "macos",
    target_os = "ios",
    all(windows, feature = "dx12"),
    all(any(target_os = "linux", target_os = "android"), feature = "vulkan"),
    all(
        any(target_os = "linux", target_os = "android", windows),
        feature = "gles"
    ),
))]
use crate::native;
#[cfg(any(
    target_os = "macos",
    target_os = "ios",
    all(any(target_os = "linux", target_os = "android"), feature = "vulkan"),
))]
use crate::utils::get_base_device_limits_from_adapter_limits;
#[cfg(any(
    target_os = "macos",
    target_os = "ios",
    all(any(target_os = "linux", target_os = "android"), feature = "vulkan"),
))]
use crate::{
    DeviceLostCallback, ErrorSinkRaw, QueueId, WGPUDeviceImpl, DEFAULT_DEVICE_LOST_HANDLER,
};
#[cfg(any(
    target_os = "macos",
    target_os = "ios",
    all(windows, feature = "dx12"),
    all(any(target_os = "linux", target_os = "android"), feature = "vulkan"),
    all(
        any(target_os = "linux", target_os = "android", windows),
        feature = "gles"
    ),
))]
use crate::{TextureData, WGPUTextureImpl};
#[cfg(any(
    target_os = "macos",
    target_os = "ios",
    all(any(target_os = "linux", target_os = "android"), feature = "vulkan"),
))]
use parking_lot::Mutex;
#[cfg(any(
    target_os = "macos",
    target_os = "ios",
    all(windows, feature = "dx12"),
    all(any(target_os = "linux", target_os = "android"), feature = "vulkan"),
    all(
        any(target_os = "linux", target_os = "android", windows),
        feature = "gles"
    ),
))]
use std::sync::{atomic, Arc};

#[cfg(any(
    target_os = "macos",
    target_os = "ios",
    all(windows, feature = "dx12"),
    all(any(target_os = "linux", target_os = "android"), feature = "vulkan"),
    all(
        any(target_os = "linux", target_os = "android", windows),
        feature = "gles"
    ),
))]
unsafe fn parse_2d_single_texture_descriptor(
    descriptor: &native::WGPUTextureDescriptor,
    fn_name: &str,
) -> Option<(
    wgt::TextureFormat,
    wgt::TextureUsages,
    wgt::TextureDescriptor<Option<std::borrow::Cow<'static, str>>, Vec<wgt::TextureFormat>>,
)> {
    let Some(format) = map_texture_format(descriptor.format) else {
        eprintln!("ERROR: [wgpu-native]: {fn_name}: an invalid format");
        return None;
    };
    let usage = crate::conv::map_texture_usage_flags(descriptor.usage);
    if descriptor.dimension != native::WGPUTextureDimension_2D
        || descriptor.size.depthOrArrayLayers != 1
        || descriptor.mipLevelCount != 1
        || descriptor.sampleCount != 1
    {
        eprintln!(
            "ERROR: [wgpu-native]: {fn_name}: only a two-dimensional texture of one layer, level and sample"
        );
        return None;
    }
    let desc = wgt::TextureDescriptor {
        label: crate::utils::string_view_into_label(descriptor.label),
        size: crate::conv::map_extent3d(&descriptor.size),
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgt::TextureDimension::D2,
        format,
        usage,
        view_formats: Vec::new(),
    };
    Some((format, usage, desc))
}

#[cfg(any(
    target_os = "macos",
    target_os = "ios",
    all(windows, feature = "dx12"),
    all(any(target_os = "linux", target_os = "android"), feature = "vulkan"),
    all(
        any(target_os = "linux", target_os = "android", windows),
        feature = "gles"
    ),
))]
unsafe fn finish_interop_texture(
    device: &crate::WGPUDeviceImpl,
    hal_texture: Box<dyn hal::DynTexture>,
    descriptor: &native::WGPUTextureDescriptor,
    desc: &wgt::TextureDescriptor<Option<std::borrow::Cow<'static, str>>, Vec<wgt::TextureFormat>>,
    initial_state: wgt::TextureUses,
    fn_name: &'static str,
) -> native::WGPUTexture {
    let (texture_id, error) =
        device
            .context
            .create_texture_from_hal(hal_texture, device.id, desc, initial_state, None);
    if let Some(cause) = error {
        crate::handle_error(&device.error_sink, cause, desc.label.clone(), fn_name);
    }
    Arc::into_raw(Arc::new(WGPUTextureImpl {
        context: device.context.clone(),
        id: texture_id,
        error_sink: device.error_sink.clone(),
        surface_id: None,
        has_surface_presented: Arc::new(atomic::AtomicBool::default()),
        data: TextureData {
            usage: descriptor.usage,
            dimension: descriptor.dimension,
            size: descriptor.size,
            format: descriptor.format,
            mip_level_count: 1,
            sample_count: 1,
        },
    }))
}

#[cfg(any(
    target_os = "macos",
    target_os = "ios",
    all(any(target_os = "linux", target_os = "android"), feature = "vulkan"),
))]
unsafe fn map_interop_device_descriptor(
    context: &crate::Context,
    adapter_id: wgc::id::AdapterId,
    descriptor: Option<&native::WGPUDeviceDescriptor>,
) -> (
    wgt::DeviceDescriptor<Option<std::borrow::Cow<'static, str>>>,
    Option<crate::UncapturedErrorCallback>,
    DeviceLostCallback,
) {
    let base_limits =
        get_base_device_limits_from_adapter_limits(&context.adapter_limits(adapter_id));
    match descriptor {
        Some(descriptor) => {
            let (desc, error_callback) = crate::follow_chain!(
                map_device_descriptor((descriptor, base_limits),
                WGPUSType_DeviceExtras => native::WGPUDeviceExtras)
            );
            let handler = DeviceLostCallback {
                callback: descriptor.deviceLostCallbackInfo.callback,
                userdata: crate::new_userdata!(descriptor.deviceLostCallbackInfo),
            };
            (desc, error_callback, handler)
        }
        None => (
            wgt::DeviceDescriptor {
                required_limits: base_limits,
                ..Default::default()
            },
            None,
            DEFAULT_DEVICE_LOST_HANDLER,
        ),
    }
}

#[cfg(any(
    target_os = "macos",
    target_os = "ios",
    all(any(target_os = "linux", target_os = "android"), feature = "vulkan"),
))]
fn wrap_interop_device(
    context: &Arc<crate::Context>,
    device_id: wgc::id::DeviceId,
    queue_id: wgc::id::QueueId,
    error_callback: Option<crate::UncapturedErrorCallback>,
    device_lost_handler: DeviceLostCallback,
) -> native::WGPUDevice {
    Arc::into_raw(Arc::new_cyclic(|device| {
        let mut error_sink = ErrorSinkRaw::new(device_lost_handler, device.clone());
        if let Some(error_callback) = error_callback {
            error_sink.uncaptured_handler = error_callback;
        }
        WGPUDeviceImpl {
            context: context.clone(),
            id: device_id,
            queue: Arc::new(QueueId {
                context: context.clone(),
                id: queue_id,
            }),
            error_sink: Arc::new(Mutex::new(error_sink)),
        }
    }))
}

// -----------------------------------------------------------------------------
// macOS & iOS (Metal)
// -----------------------------------------------------------------------------

#[cfg(any(target_os = "macos", target_os = "ios"))]
mod metal_interop {
    use super::*;
    use crate::WGPUAdapterImpl;
    use objc2::rc::Retained;
    use objc2::runtime::ProtocolObject;
    use objc2_metal::{MTLCommandQueue, MTLDevice, MTLTexture, MTLTextureType};

    /// The adapter of `context` whose Metal device is `device` (the same registry identifier),
    /// or the first Metal adapter.
    fn metal_adapter(
        context: &crate::Context,
        device: &ProtocolObject<dyn MTLDevice>,
    ) -> Option<wgc::id::AdapterId> {
        let registry_id = device.registryID();
        let adapters = context.enumerate_adapters(wgt::Backends::METAL, false);
        let mut first = None;
        for adapter in adapters {
            // SAFETY: the adapter is a Metal adapter (enumerated for the Metal backend).
            let matches = unsafe { context.adapter_as_hal::<hal::api::Metal>(adapter) }
                .is_some_and(|hal_adapter| hal_adapter.raw_device().registryID() == registry_id);
            if matches {
                return Some(adapter);
            }
            first.get_or_insert(adapter);
        }
        first
    }

    #[no_mangle]
    pub unsafe extern "C" fn wgpuInstanceCreateDeviceFromMetal(
        instance: native::WGPUInstance,
        mtl_device: *mut std::ffi::c_void,
        mtl_queue: *mut std::ffi::c_void,
        descriptor: Option<&native::WGPUDeviceDescriptor>,
    ) -> native::WGPUDevice {
        let instance = instance.as_ref().expect("invalid instance");
        let context = &instance.context;
        let (Some(raw_device), Some(raw_queue)) = (
            Retained::retain(mtl_device.cast::<ProtocolObject<dyn MTLDevice>>()),
            Retained::retain(mtl_queue.cast::<ProtocolObject<dyn MTLCommandQueue>>()),
        ) else {
            eprintln!("ERROR: [wgpu-native]: wgpuInstanceCreateDeviceFromMetal: a null Metal device or queue");
            return std::ptr::null_mut();
        };
        let Some(adapter_id) = metal_adapter(context, &raw_device) else {
            eprintln!("ERROR: [wgpu-native]: wgpuInstanceCreateDeviceFromMetal: the instance has no Metal adapter");
            return std::ptr::null_mut();
        };
        // Released after the device is created (the device keeps what it needs of the adapter).
        let adapter = Arc::new(WGPUAdapterImpl {
            context: context.clone(),
            id: adapter_id,
        });
        let (desc, error_callback, device_lost_handler) =
            map_interop_device_descriptor(context, adapter_id, descriptor);
        let open = hal::OpenDevice::<hal::api::Metal> {
            device: hal::metal::Device::device_from_raw(
                raw_device,
                desc.required_features,
                &desc.required_limits,
            ),
            queue: hal::metal::Queue::queue_from_raw(raw_queue, 1.0),
        };
        let result = context.create_device_from_hal(adapter_id, open.into(), &desc, None, None);
        drop(adapter);
        match result {
            Ok((device_id, queue_id)) => wrap_interop_device(
                context,
                device_id,
                queue_id,
                error_callback,
                device_lost_handler,
            ),
            Err(error) => {
                eprintln!("ERROR: [wgpu-native]: wgpuInstanceCreateDeviceFromMetal: {error}");
                std::ptr::null_mut()
            }
        }
    }

    #[no_mangle]
    pub unsafe extern "C" fn wgpuDeviceCreateTextureFromMetal(
        device: native::WGPUDevice,
        mtl_texture: *mut std::ffi::c_void,
        descriptor: Option<&native::WGPUTextureDescriptor>,
    ) -> native::WGPUTexture {
        let device = device.as_ref().expect("invalid device");
        let descriptor = descriptor.expect("invalid descriptor");
        let Some((format, usage, desc)) =
            parse_2d_single_texture_descriptor(descriptor, "wgpuDeviceCreateTextureFromMetal")
        else {
            return std::ptr::null_mut();
        };
        let Some(raw) = Retained::retain(mtl_texture.cast::<ProtocolObject<dyn MTLTexture>>())
        else {
            eprintln!(
                "ERROR: [wgpu-native]: wgpuDeviceCreateTextureFromMetal: a null Metal texture"
            );
            return std::ptr::null_mut();
        };
        let hal_texture = hal::metal::Device::texture_from_raw(
            raw,
            format,
            MTLTextureType::Type2D,
            1,
            1,
            hal::CopyExtent {
                width: descriptor.size.width,
                height: descriptor.size.height,
                depth: 1,
            },
            None,
        );
        // Drawables are written before read; read-only external media frames already hold valid pixels.
        let initial_state = if usage.contains(wgt::TextureUsages::RENDER_ATTACHMENT) {
            wgt::TextureUses::UNINITIALIZED
        } else {
            wgt::TextureUses::RESOURCE
        };
        finish_interop_texture(
            device,
            Box::new(hal_texture),
            descriptor,
            &desc,
            initial_state,
            "wgpuDeviceCreateTextureFromMetal",
        )
    }
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
pub use metal_interop::{wgpuDeviceCreateTextureFromMetal, wgpuInstanceCreateDeviceFromMetal};

// -----------------------------------------------------------------------------
// Windows (Direct3D 12)
// -----------------------------------------------------------------------------

#[cfg(all(windows, feature = "dx12"))]
mod dx12_interop {
    use super::*;
    use windows::Win32::Foundation::HANDLE;
    use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

    #[no_mangle]
    pub unsafe extern "C" fn wgpuDeviceGetDx12AdapterLuid(
        device: native::WGPUDevice,
        out_luid: *mut u8,
    ) -> native::WGPUBool {
        let Some(device) = device.as_ref() else {
            return 0;
        };
        if out_luid.is_null() {
            return 0;
        }
        let Some(hal_device) = device.context.device_as_hal::<hal::api::Dx12>(device.id) else {
            return 0;
        };
        let luid = hal_device.raw_device().GetAdapterLuid();
        let low = luid.LowPart.to_le_bytes();
        let high = luid.HighPart.to_le_bytes();
        let mut bytes = [0u8; 8];
        bytes[..4].copy_from_slice(&low);
        bytes[4..].copy_from_slice(&high);
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), out_luid, 8);
        1
    }

    #[no_mangle]
    pub unsafe extern "C" fn wgpuDeviceCreateTextureFromDx12SharedHandle(
        device: native::WGPUDevice,
        nt_handle: *mut std::ffi::c_void,
        descriptor: Option<&native::WGPUTextureDescriptor>,
    ) -> native::WGPUTexture {
        let Some(device) = device.as_ref() else {
            return std::ptr::null_mut();
        };
        let Some(descriptor) = descriptor else {
            return std::ptr::null_mut();
        };
        if nt_handle.is_null() {
            eprintln!(
                "ERROR: [wgpu-native]: wgpuDeviceCreateTextureFromDx12SharedHandle: null NT handle"
            );
            return std::ptr::null_mut();
        }
        let Some((format, _usage, desc)) = parse_2d_single_texture_descriptor(
            descriptor,
            "wgpuDeviceCreateTextureFromDx12SharedHandle",
        ) else {
            return std::ptr::null_mut();
        };
        let resource = {
            let Some(hal_device) = device.context.device_as_hal::<hal::api::Dx12>(device.id) else {
                eprintln!("ERROR: [wgpu-native]: wgpuDeviceCreateTextureFromDx12SharedHandle: device is not DX12");
                return std::ptr::null_mut();
            };
            let mut resource: Option<ID3D12Resource> = None;
            if let Err(error) = hal_device
                .raw_device()
                .OpenSharedHandle(HANDLE(nt_handle), &mut resource)
            {
                eprintln!(
                    "ERROR: [wgpu-native]: wgpuDeviceCreateTextureFromDx12SharedHandle: OpenSharedHandle failed: {error}"
                );
                return std::ptr::null_mut();
            }
            let Some(resource) = resource else {
                eprintln!(
                    "ERROR: [wgpu-native]: wgpuDeviceCreateTextureFromDx12SharedHandle: OpenSharedHandle gave no resource"
                );
                return std::ptr::null_mut();
            };
            resource
        };
        let hal_texture = hal::dx12::Device::texture_from_raw(
            resource,
            format,
            wgt::TextureDimension::D2,
            desc.size,
            1,
            1,
        );
        // Shared D3D12 resources begin in the COMMON state, which maps to PRESENT in wgpu-hal.
        finish_interop_texture(
            device,
            Box::new(hal_texture),
            descriptor,
            &desc,
            wgt::TextureUses::PRESENT,
            "wgpuDeviceCreateTextureFromDx12SharedHandle",
        )
    }
}

#[cfg(all(windows, feature = "dx12"))]
pub use dx12_interop::{wgpuDeviceCreateTextureFromDx12SharedHandle, wgpuDeviceGetDx12AdapterLuid};

// -----------------------------------------------------------------------------
// Linux & Android (Vulkan DMA-BUF)
// -----------------------------------------------------------------------------

#[cfg(all(any(target_os = "linux", target_os = "android"), feature = "vulkan"))]
mod vulkan_dmabuf_interop {
    use super::*;
    use ash::{ext, khr, vk};
    use std::ffi::CStr;
    use std::os::fd::{AsRawFd, BorrowedFd, IntoRawFd};

    const DRM_XR24: u32 = 0x3432_5258;
    const DRM_XB24: u32 = 0x3432_4258;
    const DRM_NV12: u32 = 0x3231_564e;
    const DRM_MOD_INVALID: u64 = 0x00ff_ffff_ffff_ffff;

    const DMABUF_EXTENSIONS: [&CStr; 5] = [
        khr::external_memory_fd::NAME,
        ext::external_memory_dma_buf::NAME,
        ext::image_drm_format_modifier::NAME,
        ext::queue_family_foreign::NAME,
        khr::image_format_list::NAME,
    ];

    unsafe fn sampled_modifiers(
        instance: &ash::Instance,
        physical: vk::PhysicalDevice,
        format: vk::Format,
    ) -> Vec<u64> {
        let mut list = vk::DrmFormatModifierPropertiesListEXT::default();
        let mut properties = vk::FormatProperties2::default().push_next(&mut list);
        instance.get_physical_device_format_properties2(physical, format, &mut properties);
        let count = list.drm_format_modifier_count as usize;
        if count == 0 {
            return Vec::new();
        }
        let mut modifiers = vec![vk::DrmFormatModifierPropertiesEXT::default(); count];
        let mut list = vk::DrmFormatModifierPropertiesListEXT::default()
            .drm_format_modifier_properties(&mut modifiers);
        let mut properties = vk::FormatProperties2::default().push_next(&mut list);
        instance.get_physical_device_format_properties2(physical, format, &mut properties);
        modifiers
            .iter()
            .filter(|entry| {
                entry.drm_format_modifier_plane_count == 1
                    && entry.drm_format_modifier != DRM_MOD_INVALID
                    && entry
                        .drm_format_modifier_tiling_features
                        .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE)
            })
            .map(|entry| entry.drm_format_modifier)
            .collect()
    }

    fn vk_format_for_wgpu(format: wgt::TextureFormat) -> Option<vk::Format> {
        match format {
            wgt::TextureFormat::Bgra8Unorm => Some(vk::Format::B8G8R8A8_UNORM),
            wgt::TextureFormat::Rgba8Unorm => Some(vk::Format::R8G8B8A8_UNORM),
            wgt::TextureFormat::R8Unorm => Some(vk::Format::R8_UNORM),
            wgt::TextureFormat::Rg8Unorm => Some(vk::Format::R8G8_UNORM),
            _ => None,
        }
    }

    #[no_mangle]
    pub unsafe extern "C" fn wgpuAdapterCreateDeviceWithVulkanDmaBuf(
        adapter: native::WGPUAdapter,
        descriptor: Option<&native::WGPUDeviceDescriptor>,
    ) -> native::WGPUDevice {
        let Some(adapter) = adapter.as_ref() else {
            return std::ptr::null_mut();
        };
        let context = &adapter.context;
        let (desc, error_callback, device_lost_handler) =
            map_interop_device_descriptor(context, adapter.id, descriptor);
        let open = {
            let Some(hal_adapter) = context.adapter_as_hal::<hal::api::Vulkan>(adapter.id) else {
                return std::ptr::null_mut();
            };
            let instance = hal_adapter.shared_instance().raw_instance();
            let Ok(available) =
                instance.enumerate_device_extension_properties(hal_adapter.raw_physical_device())
            else {
                return std::ptr::null_mut();
            };
            let has = |name: &CStr| {
                available.iter().any(|ext| {
                    ext.extension_name_as_c_str()
                        .is_ok_and(|found| found == name)
                })
            };
            if !DMABUF_EXTENSIONS.iter().all(|name| has(*name)) {
                return std::ptr::null_mut();
            }
            let callback: Box<hal::vulkan::CreateDeviceCallback<'_>> = Box::new(|args| {
                for name in DMABUF_EXTENSIONS {
                    if !args.extensions.contains(&name) {
                        args.extensions.push(name);
                    }
                }
            });
            match hal_adapter.open_with_callback(
                desc.required_features,
                &desc.required_limits,
                &desc.memory_hints,
                Some(callback),
            ) {
                Ok(open) => open,
                Err(_) => return std::ptr::null_mut(),
            }
        };
        match context.create_device_from_hal(adapter.id, open.into(), &desc, None, None) {
            Ok((device_id, queue_id)) => wrap_interop_device(
                context,
                device_id,
                queue_id,
                error_callback,
                device_lost_handler,
            ),
            Err(_) => std::ptr::null_mut(),
        }
    }

    #[no_mangle]
    pub unsafe extern "C" fn wgpuDeviceGetVulkanDeviceUuid(
        device: native::WGPUDevice,
        out_uuid: *mut u8,
    ) -> native::WGPUBool {
        let Some(device) = device.as_ref() else {
            return 0;
        };
        if out_uuid.is_null() {
            return 0;
        }
        let Some(hal_device) = device.context.device_as_hal::<hal::api::Vulkan>(device.id) else {
            return 0;
        };
        let instance = hal_device.shared_instance().raw_instance();
        let physical = hal_device.raw_physical_device();
        let mut id = vk::PhysicalDeviceIDProperties::default();
        let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut id);
        instance.get_physical_device_properties2(physical, &mut properties);
        std::ptr::copy_nonoverlapping(id.device_uuid.as_ptr(), out_uuid, 16);
        1
    }

    #[no_mangle]
    pub unsafe extern "C" fn wgpuDeviceEnumerateVulkanDmaBufFormats(
        device: native::WGPUDevice,
        out_formats: *mut native::WGPUDmaBufFormat,
        capacity: usize,
    ) -> usize {
        let Some(device) = device.as_ref() else {
            return 0;
        };
        let Some(hal_device) = device.context.device_as_hal::<hal::api::Vulkan>(device.id) else {
            return 0;
        };
        let instance = hal_device.shared_instance().raw_instance();
        let physical = hal_device.raw_physical_device();
        let mut formats = Vec::new();
        for (drm, format) in [
            (DRM_XR24, vk::Format::B8G8R8A8_UNORM),
            (DRM_XB24, vk::Format::R8G8B8A8_UNORM),
        ] {
            for modifier in sampled_modifiers(instance, physical, format) {
                formats.push(native::WGPUDmaBufFormat {
                    drmFormat: drm,
                    _padding: 0,
                    drmModifier: modifier,
                });
            }
        }
        let chroma = sampled_modifiers(instance, physical, vk::Format::R8G8_UNORM);
        for modifier in sampled_modifiers(instance, physical, vk::Format::R8_UNORM) {
            if chroma.contains(&modifier) {
                formats.push(native::WGPUDmaBufFormat {
                    drmFormat: DRM_NV12,
                    _padding: 0,
                    drmModifier: modifier,
                });
            }
        }
        if !out_formats.is_null() && capacity > 0 {
            let count = formats.len().min(capacity);
            std::ptr::copy_nonoverlapping(formats.as_ptr(), out_formats, count);
        }
        formats.len()
    }

    #[no_mangle]
    pub unsafe extern "C" fn wgpuDeviceCreateTextureFromVulkanDmaBuf(
        device: native::WGPUDevice,
        plane: Option<&native::WGPUDmaBufPlaneDescriptor>,
        descriptor: Option<&native::WGPUTextureDescriptor>,
    ) -> native::WGPUTexture {
        let Some(device) = device.as_ref() else {
            return std::ptr::null_mut();
        };
        let Some(plane) = plane else {
            return std::ptr::null_mut();
        };
        let Some(descriptor) = descriptor else {
            return std::ptr::null_mut();
        };
        if plane.fd < 0 || plane.modifier == DRM_MOD_INVALID {
            return std::ptr::null_mut();
        }
        let Some((wgpu_format, _usage, desc)) = parse_2d_single_texture_descriptor(
            descriptor,
            "wgpuDeviceCreateTextureFromVulkanDmaBuf",
        ) else {
            return std::ptr::null_mut();
        };
        let Some(vk_format) = vk_format_for_wgpu(wgpu_format) else {
            eprintln!(
                "ERROR: [wgpu-native]: wgpuDeviceCreateTextureFromVulkanDmaBuf: unsupported format"
            );
            return std::ptr::null_mut();
        };
        let (api, memory_fd, queue, queue_family) = {
            let Some(hal_device) = device.context.device_as_hal::<hal::api::Vulkan>(device.id)
            else {
                return std::ptr::null_mut();
            };
            let instance = hal_device.shared_instance().raw_instance();
            let api = hal_device.raw_device().clone();
            let memory_fd = khr::external_memory_fd::Device::new(instance, &api);
            (
                api,
                memory_fd,
                hal_device.raw_queue(),
                hal_device.queue_family_index(),
            )
        };
        let Ok(owned) = BorrowedFd::borrow_raw(plane.fd).try_clone_to_owned() else {
            return std::ptr::null_mut();
        };
        let handle_type = vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT;
        let mut fd_properties = vk::MemoryFdPropertiesKHR::default();
        if memory_fd
            .get_memory_fd_properties(handle_type, owned.as_raw_fd(), &mut fd_properties)
            .is_err()
        {
            return std::ptr::null_mut();
        }
        let layouts = [vk::SubresourceLayout::default()
            .offset(u64::from(plane.offset))
            .row_pitch(u64::from(plane.stride))];
        let mut explicit = vk::ImageDrmFormatModifierExplicitCreateInfoEXT::default()
            .drm_format_modifier(plane.modifier)
            .plane_layouts(&layouts);
        let mut external = vk::ExternalMemoryImageCreateInfo::default().handle_types(handle_type);
        let create_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk_format)
            .extent(vk::Extent3D {
                width: desc.size.width,
                height: desc.size.height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT)
            .usage(vk::ImageUsageFlags::SAMPLED)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .push_next(&mut explicit)
            .push_next(&mut external);
        let Ok(image) = api.create_image(&create_info, None) else {
            return std::ptr::null_mut();
        };
        let requirements = api.get_image_memory_requirements(image);
        let bits = requirements.memory_type_bits & fd_properties.memory_type_bits;
        if bits == 0 {
            api.destroy_image(image, None);
            return std::ptr::null_mut();
        }
        let mut import_fd = vk::ImportMemoryFdInfoKHR::default()
            .handle_type(handle_type)
            .fd(owned.as_raw_fd());
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
        let alloc_size = requirements.size.max(plane.memorySize);
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(alloc_size)
            .memory_type_index(bits.trailing_zeros())
            .push_next(&mut import_fd)
            .push_next(&mut dedicated);
        let Ok(memory) = api.allocate_memory(&alloc_info, None) else {
            api.destroy_image(image, None);
            return std::ptr::null_mut();
        };
        // Vulkan owns the duplicated fd after successful vkAllocateMemory.
        let _ = owned.into_raw_fd();
        if api.bind_image_memory(image, memory, 0).is_err() {
            api.destroy_image(image, None);
            api.free_memory(memory, None);
            return std::ptr::null_mut();
        }

        // Acquire the imported image from VK_QUEUE_FAMILY_FOREIGN_EXT into SHADER_READ_ONLY_OPTIMAL.
        let pool_info = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::TRANSIENT)
            .queue_family_index(queue_family);
        let Ok(pool) = api.create_command_pool(&pool_info, None) else {
            api.destroy_image(image, None);
            api.free_memory(memory, None);
            return std::ptr::null_mut();
        };
        let alloc_cmd = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmd = match api.allocate_command_buffers(&alloc_cmd) {
            Ok(cmds) => cmds[0],
            Err(_) => {
                api.destroy_command_pool(pool, None);
                api.destroy_image(image, None);
                api.free_memory(memory, None);
                return std::ptr::null_mut();
            }
        };
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);
        let barrier = vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::empty())
            .dst_access_mask(vk::AccessFlags::SHADER_READ)
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_FOREIGN_EXT)
            .dst_queue_family_index(queue_family)
            .image(image)
            .subresource_range(range);
        let fence = match api
            .begin_command_buffer(cmd, &begin)
            .and_then(|()| {
                api.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[barrier],
                );
                api.end_command_buffer(cmd)
            })
            .and_then(|()| api.create_fence(&vk::FenceCreateInfo::default(), None))
        {
            Ok(fence) => fence,
            Err(_) => {
                api.destroy_command_pool(pool, None);
                api.destroy_image(image, None);
                api.free_memory(memory, None);
                return std::ptr::null_mut();
            }
        };
        let cmds = [cmd];
        let submit = vk::SubmitInfo::default().command_buffers(&cmds);
        if api.queue_submit(queue, &[submit], fence).is_err() {
            api.destroy_fence(fence, None);
            api.destroy_command_pool(pool, None);
            api.destroy_image(image, None);
            api.free_memory(memory, None);
            return std::ptr::null_mut();
        }

        let hal_descriptor = hal::TextureDescriptor {
            label: desc.label.as_deref(),
            size: desc.size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgt::TextureDimension::D2,
            format: wgpu_format,
            usage: wgt::TextureUses::RESOURCE,
            memory_flags: hal::MemoryFlags::empty(),
            view_formats: Vec::new(),
        };
        let release = api.clone();
        let hal_texture = {
            let Some(hal_device) = device.context.device_as_hal::<hal::api::Vulkan>(device.id)
            else {
                let _ = api.wait_for_fences(&[fence], true, u64::MAX);
                api.destroy_fence(fence, None);
                api.destroy_command_pool(pool, None);
                api.destroy_image(image, None);
                api.free_memory(memory, None);
                return std::ptr::null_mut();
            };
            hal_device.texture_from_raw(
                image,
                &hal_descriptor,
                Some(Box::new(move || {
                    let _ = release.wait_for_fences(&[fence], true, u64::MAX);
                    release.destroy_fence(fence, None);
                    release.destroy_command_pool(pool, None);
                    release.destroy_image(image, None);
                    release.free_memory(memory, None);
                })),
                hal::vulkan::TextureMemory::External,
            )
        };
        finish_interop_texture(
            device,
            Box::new(hal_texture),
            descriptor,
            &desc,
            wgt::TextureUses::RESOURCE,
            "wgpuDeviceCreateTextureFromVulkanDmaBuf",
        )
    }
}

#[cfg(all(any(target_os = "linux", target_os = "android"), feature = "vulkan"))]
pub use vulkan_dmabuf_interop::{
    wgpuAdapterCreateDeviceWithVulkanDmaBuf, wgpuDeviceCreateTextureFromVulkanDmaBuf,
    wgpuDeviceEnumerateVulkanDmaBufFormats, wgpuDeviceGetVulkanDeviceUuid,
};

// -----------------------------------------------------------------------------
// OpenGL / GLES (Linux, Android, Windows)
// -----------------------------------------------------------------------------

#[cfg(all(
    any(target_os = "linux", target_os = "android", windows),
    feature = "gles"
))]
mod gles_interop {
    use super::*;
    use std::num::NonZeroU32;

    #[no_mangle]
    pub unsafe extern "C" fn wgpuDeviceCreateTextureFromGlesTexture(
        device: native::WGPUDevice,
        gl_texture_name: u32,
        descriptor: Option<&native::WGPUTextureDescriptor>,
    ) -> native::WGPUTexture {
        let Some(device) = device.as_ref() else {
            return std::ptr::null_mut();
        };
        let Some(descriptor) = descriptor else {
            return std::ptr::null_mut();
        };
        let Some(name) = NonZeroU32::new(gl_texture_name) else {
            return std::ptr::null_mut();
        };
        let Some((format, _usage, desc)) = parse_2d_single_texture_descriptor(
            descriptor,
            "wgpuDeviceCreateTextureFromGlesTexture",
        ) else {
            return std::ptr::null_mut();
        };
        let hal_descriptor = hal::TextureDescriptor {
            label: desc.label.as_deref(),
            size: desc.size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgt::TextureDimension::D2,
            format,
            usage: wgt::TextureUses::RESOURCE,
            memory_flags: hal::MemoryFlags::empty(),
            view_formats: Vec::new(),
        };
        let hal_texture = {
            let Some(hal_device) = device.context.device_as_hal::<hal::api::Gles>(device.id) else {
                return std::ptr::null_mut();
            };
            // Borrowed: the producer's GL context owns deletion of the texture name.
            hal_device.texture_from_raw(name, &hal_descriptor, Some(Box::new(|| {})))
        };
        finish_interop_texture(
            device,
            Box::new(hal_texture),
            descriptor,
            &desc,
            wgt::TextureUses::RESOURCE,
            "wgpuDeviceCreateTextureFromGlesTexture",
        )
    }
}

#[cfg(all(
    any(target_os = "linux", target_os = "android", windows),
    feature = "gles"
))]
pub use gles_interop::wgpuDeviceCreateTextureFromGlesTexture;
