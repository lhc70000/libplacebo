/*
 * This file is part of libplacebo.
 *
 * libplacebo is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * libplacebo is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with libplacebo. If not, see <http://www.gnu.org/licenses/>.
 */

#include "gpu.h"
#include "metal_ops.h"

pl_buf pl_metal_buf_create(pl_gpu gpu, const struct pl_buf_params *params)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    id<MTLDevice> device = (__bridge id<MTLDevice>) p->ctx->metal->device;

    struct pl_buf_t *buf = pl_zalloc_obj(NULL, buf, struct pl_buf_metal);
    buf->params = *params;
    buf->params.initial_data = NULL;

    struct pl_buf_metal *buf_p = PL_PRIV(buf);

    bool host_accessible = params->host_readable || params->host_writable;
    MTLResourceOptions options = host_accessible
        ? MTLResourceStorageModeShared
        : MTLResourceStorageModePrivate;

    buf_p->host_visible = host_accessible;

    id<MTLBuffer> mtl_buf = [device newBufferWithLength:params->size options:options];
    if (!mtl_buf) {
        PL_ERR(gpu, "Failed to allocate MTLBuffer of size %zu", params->size);
        goto error;
    }

    buf_p->buf = (void *) CFBridgingRetain(mtl_buf);

    if (params->initial_data) {
        if (host_accessible) {
            memcpy(mtl_buf.contents, params->initial_data, params->size);
        } else {
            id<MTLBuffer> staging = [device newBufferWithBytes:params->initial_data
                                                        length:params->size
                                                       options:MTLResourceStorageModeShared];
            if (!staging) {
                PL_ERR(gpu, "Failed to allocate staging buffer for initial_data");
                goto error;
            }

            id<MTLBlitCommandEncoder> blit = metal_blit_enc_get(p);
            [blit copyFromBuffer:staging
                    sourceOffset:0
                        toBuffer:mtl_buf
               destinationOffset:0
                            size:params->size];
            // Non-blocking: staging released via completion handler once GPU is done.
            metal_cmd_submit_with_staging(p, staging);
        }
    }

    return buf;

error:
    pl_metal_buf_destroy(gpu, buf);
    return NULL;
}

void pl_metal_buf_destroy(pl_gpu gpu, pl_buf buf)
{
    struct pl_buf_metal *buf_p = PL_PRIV(buf);
    (void) gpu;

    if (buf_p->buf)
        CFBridgingRelease(buf_p->buf);

    pl_free((void *) buf);
}

void pl_metal_buf_write(pl_gpu gpu, pl_buf buf, size_t offset,
                        const void *data, size_t size)
{
    struct pl_buf_metal *buf_p = PL_PRIV(buf);
    id<MTLBuffer> mtl_buf = (__bridge id<MTLBuffer>) buf_p->buf;

    if (buf_p->host_visible) {
        // MTLStorageModeShared is always CPU-coherent on macOS.
        memcpy((char *) mtl_buf.contents + offset, data, size);
        return;
    }

    // newBufferWithBytes:length:options: copies `data` immediately, so the
    // caller's pointer is safe to reuse on return. The staging buffer is
    // released asynchronously once the GPU blit completes.
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    id<MTLDevice> device = (__bridge id<MTLDevice>) p->ctx->metal->device;

    id<MTLBuffer> staging = [device newBufferWithBytes:data
                                               length:size
                                              options:MTLResourceStorageModeShared];
    if (!staging) {
        PL_ERR(gpu, "Failed to allocate staging buffer for buf_write");
        return;
    }

    id<MTLBlitCommandEncoder> blit = metal_blit_enc_get(p);
    [blit copyFromBuffer:staging
            sourceOffset:0
                toBuffer:mtl_buf
       destinationOffset:offset
                    size:size];
    metal_cmd_submit_with_staging(p, staging);
}

bool pl_metal_buf_read(pl_gpu gpu, pl_buf buf, size_t offset,
                       void *dest, size_t size)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    struct pl_buf_metal *buf_p = PL_PRIV(buf);
    id<MTLBuffer> mtl_buf = (__bridge id<MTLBuffer>) buf_p->buf;

    if (buf_p->host_visible) {
        // Flush any pending command buffer so GPU blits into this shared buffer
        // (e.g. from pl_buf_copy with a private source) are visible to the CPU.
        metal_cmd_submit(p, true);
        memcpy(dest, (const char *) mtl_buf.contents + offset, size);
        return true;
    }

    id<MTLDevice> device = (__bridge id<MTLDevice>) p->ctx->metal->device;

    id<MTLBuffer> staging = [device newBufferWithLength:size
                                               options:MTLResourceStorageModeShared];
    if (!staging) {
        PL_ERR(gpu, "Failed to allocate staging buffer for buf_read");
        return false;
    }

    id<MTLBlitCommandEncoder> blit = metal_blit_enc_get(p);
    [blit copyFromBuffer:mtl_buf
            sourceOffset:offset
                toBuffer:staging
       destinationOffset:0
                    size:size];
    metal_cmd_submit(p, true);

    memcpy(dest, staging.contents, size);
    return true;
}

void pl_metal_buf_copy(pl_gpu gpu, pl_buf dst, size_t dst_offset,
                       pl_buf src, size_t src_offset, size_t size)
{
    struct pl_gpu_metal *p     = PL_PRIV(gpu);
    struct pl_buf_metal *src_p = PL_PRIV(src);
    struct pl_buf_metal *dst_p = PL_PRIV(dst);

    id<MTLBuffer> mtl_src = (__bridge id<MTLBuffer>) src_p->buf;
    id<MTLBuffer> mtl_dst = (__bridge id<MTLBuffer>) dst_p->buf;

    // Optimize host->host copies (both Shared) via memcpy to avoid GPU sync.
    if (src_p->host_visible && dst_p->host_visible) {
        memcpy((char *) mtl_dst.contents + dst_offset,
               (const char *) mtl_src.contents + src_offset, size);
        return;
    }

    id<MTLBlitCommandEncoder> blit = metal_blit_enc_get(p);
    [blit copyFromBuffer:mtl_src
            sourceOffset:src_offset
                toBuffer:mtl_dst
       destinationOffset:dst_offset
                    size:size];
    // Leave the command buffer open; it will be committed at gpu_flush/finish.
}
