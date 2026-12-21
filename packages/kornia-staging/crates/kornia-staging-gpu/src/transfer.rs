//! Host/device transfer primitives.
use crate::runtime::GpuError;
/// Upload a host slice through one aligned allocation.
pub fn upload<R: cubecl::prelude::Runtime>(
    client: &cubecl::prelude::ComputeClient<R>,
    bytes: &[u8],
) -> Result<cubecl::server::Handle, GpuError> {
    // Copy directly into aligned owned storage; create_from_slice copies
    // through two Vecs before allocating this same aligned storage.
    crate::runtime::guarded(GpuError::DeviceLost { what: "upload" }, || {
        Ok(upload_inner(client, bytes))
    })
}

pub(crate) fn upload_inner<R: cubecl::prelude::Runtime>(
    client: &cubecl::prelude::ComputeClient<R>,
    bytes: &[u8],
) -> cubecl::server::Handle {
    let mut data = cubecl::bytes::Bytes::from_elems(Vec::<u8>::new());
    data.extend_from_byte_slice(bytes);
    client.create(data)
}

/// Log the `ServerError` reason (since `GpuError` is `Copy`) and return `DeviceReadFailed`.
pub fn read_failed(what: &'static str, error: &cubecl::server::ServerError) -> GpuError {
    log::warn!("reading {what} from the device failed: {error}");
    GpuError::DeviceReadFailed { what }
}

/// Storage binding alignment and maximum size, in bytes.
pub fn binding_limits<R: cubecl::prelude::Runtime>(
    client: &cubecl::prelude::ComputeClient<R>,
) -> (usize, usize) {
    let memory = &client.properties().memory;
    (
        (memory.alignment as usize).max(256),
        memory.max_page_size as usize,
    )
}

/// Download handles together, converting device failures and unwinds to typed errors.
pub fn read_buffers<R: cubecl::prelude::Runtime>(
    client: &cubecl::prelude::ComputeClient<R>,
    handles: Vec<cubecl::server::Handle>,
    what: &'static str,
) -> Result<Vec<cubecl::bytes::Bytes>, GpuError> {
    read_with_lookahead(client, handles, what, || Ok(()))
}

/// Submit a readback, enqueue independent work after the copy submission, then wait.
pub fn read_with_lookahead<R: cubecl::prelude::Runtime>(
    client: &cubecl::prelude::ComputeClient<R>,
    handles: Vec<cubecl::server::Handle>,
    what: &'static str,
    after_copy: impl FnOnce() -> Result<(), GpuError>,
) -> Result<Vec<cubecl::bytes::Bytes>, GpuError> {
    crate::runtime::guarded(GpuError::DeviceLost { what }, || {
        read_inner(client, handles, what, after_copy)
    })
}

pub(crate) fn read_inner<R: cubecl::prelude::Runtime>(
    client: &cubecl::prelude::ComputeClient<R>,
    handles: Vec<cubecl::server::Handle>,
    what: &'static str,
    after_copy: impl FnOnce() -> Result<(), GpuError>,
) -> Result<Vec<cubecl::bytes::Bytes>, GpuError> {
    #[cfg(test)]
    if crate::fault::armed("blocking read") {
        return Err(GpuError::DeviceReadFailed { what });
    }
    let expected = handles.len();
    let pending = client.read_async(handles);
    after_copy()?;
    let bytes =
        cubecl::future::reader::read_sync(pending).map_err(|error| read_failed(what, &error))?;
    if bytes.len() != expected {
        return Err(GpuError::DeviceReadFailed { what });
    }
    Ok(bytes)
}

/// Run device work on the client's exclusive server thread.
pub fn execute_exclusive<R, T, E>(
    client: &cubecl::prelude::ComputeClient<R>,
    what: &'static str,
    body: impl FnOnce() -> Result<T, E> + Send,
) -> Result<T, E>
where
    R: cubecl::prelude::Runtime,
    T: Send + 'static,
    E: From<GpuError> + Send + 'static,
{
    crate::runtime::guarded(GpuError::DeviceLost { what }, || {
        client
            .exclusive(|| crate::runtime::guarded(GpuError::DeviceLost { what }, body))
            .map_err(|error| E::from(read_failed(what, &error)))?
    })
}

#[cfg(all(test, feature = "wgpu"))]
mod tests {
    use super::*;
    use crate::runtime::gpu_client;

    #[test]
    fn coalesced_read_buffers_preserves_unaligned_slices_and_out_of_order_drops() {
        let client = gpu_client().unwrap();
        let payloads: Vec<Vec<u8>> = vec![
            vec![0xA5],
            (0..5u8).map(|i| i.wrapping_mul(17)).collect(),
            (0..67u8).map(|i| i.wrapping_add(3)).collect(),
            (0..4099usize).map(|i| (i * 31) as u8).collect(),
        ];

        // Repeat across several rounds so the shared staging buffer is unmapped and reused.
        for round in 0..4u8 {
            let expected: Vec<Vec<u8>> = payloads
                .iter()
                .map(|p| p.iter().map(|b| b.wrapping_add(round)).collect())
                .collect();
            let handles: Vec<_> = expected
                .iter()
                .map(|bytes| upload(&client, bytes).unwrap())
                .collect();
            let mut reads = read_buffers(&client, handles, "coalesced test").unwrap();
            assert_eq!(reads.len(), expected.len());
            // Verify and drop slices in reverse order so SharedMappedStaging survives until the last drop.
            for (got, want) in reads.drain(..).rev().zip(expected.iter().rev()) {
                assert_eq!(&got[..], &want[..]);
            }
        }
    }

    #[test]
    fn read_with_lookahead_returns_exact_bytes_while_submitting_next_work() {
        let client = gpu_client().unwrap();
        let first: Vec<u8> = (0..256usize).map(|i| (i ^ 0x5A) as u8).collect();
        let second: Vec<u8> = (0..512usize).map(|i| (i * 7) as u8).collect();
        let third: Vec<u8> = (0..128usize).map(|i| (255 - i) as u8).collect();

        let h1 = upload(&client, &first).unwrap();
        let h2 = upload(&client, &second).unwrap();
        let mut lookahead_handle = None;
        let reads = read_with_lookahead(&client, vec![h1, h2], "lookahead test", || {
            lookahead_handle = Some(upload(&client, &third)?);
            Ok(())
        })
        .unwrap();
        assert_eq!(&reads[0][..], &first[..]);
        assert_eq!(&reads[1][..], &second[..]);

        let next = read_buffers(
            &client,
            vec![lookahead_handle.unwrap()],
            "lookahead follow-up",
        )
        .unwrap();
        assert_eq!(&next[0][..], &third[..]);
    }

    #[test]
    fn coalesced_bytes_copy_on_write_and_dropped_read_future_leave_pool_healthy() {
        let client = gpu_client().unwrap();
        let a: Vec<u8> = vec![1, 2, 3, 4, 5, 6, 7];
        let b: Vec<u8> = vec![10, 20, 30, 40, 50];

        // Mutating one coalesced Bytes triggers copy-on-write without affecting siblings.
        let handles = vec![upload(&client, &a).unwrap(), upload(&client, &b).unwrap()];
        let mut reads = read_buffers(&client, handles, "cow test").unwrap();
        reads[0][0] = 99;
        assert_eq!(reads[0][0], 99);
        assert_eq!(&reads[0][1..], &a[1..]);
        assert_eq!(&reads[1][..], &b[..]);

        // Dropping an unawaited coalesced read future must unmap the staging page cleanly
        // so the subsequent read reuses the pool without `BufferStillMapped`.
        let h1 = upload(&client, &a).unwrap();
        let h2 = upload(&client, &b).unwrap();
        let dropped_future = client.read_async(vec![h1, h2]);
        drop(dropped_future);

        let follow_up = read_buffers(
            &client,
            vec![upload(&client, &a).unwrap(), upload(&client, &b).unwrap()],
            "post-drop reuse",
        )
        .unwrap();
        assert_eq!(&follow_up[0][..], &a[..]);
        assert_eq!(&follow_up[1][..], &b[..]);
    }
}
