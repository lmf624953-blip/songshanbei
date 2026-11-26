"""Isolated temporal decode storage experiment; leave decoder/blends unchanged.

Apply the supplied device pixel transform to finalized temporal chunks, copy
them to CPU, and retain only a cloned raw overlap on the device. No decoder
output, latent, condition or random input is reused between requests.
"""


def decode_to_cpu(vae,z,device_transform):
    import torch
    tokens_chunk_size=vae.tokens_chunk_size
    token_drop=vae.config.token_drop
    temporal_ratio=vae.temporal_compression_ratio
    chunk_num_frames=tokens_chunk_size*temporal_ratio
    num_tokens=z.shape[2]+token_drop
    pad_tokens=(-num_tokens)%tokens_chunk_size
    num_chunks=(num_tokens+pad_tokens)//tokens_chunk_size-int(token_drop>0)
    if pad_tokens>0:
        z=torch.cat([z,z[:,:,-1:].repeat(1,1,pad_tokens,1,1)],dim=2)
    decoded_chunks=[]
    overlap=None
    for index in range(num_chunks):
        start=index*tokens_chunk_size
        clip=vae._decode_clip(z[:,:,start:start+tokens_chunk_size+vae.token_overlap])
        for part in range(int(token_drop>0)+1):
            frame_start=part*chunk_num_frames
            chunk=clip[:,:,frame_start:frame_start+chunk_num_frames]
            chunk=chunk[:,:,vae.frame_pre_padding:]
            if part==0:
                if overlap is not None:
                    chunk=vae._blend(overlap,chunk,vae.frame_overlap,dim=-3)
                # Synchronous transfer: all device work finishes before return.
                decoded_chunks.append(device_transform(chunk).cpu())
            else:
                # A view would keep the entire raw clip allocation resident.
                overlap=chunk.clone()
        del chunk,clip
    if overlap is not None:
        decoded_chunks.append(device_transform(overlap).cpu())
    decoded=torch.cat(decoded_chunks,dim=2)
    if pad_tokens>0:
        intra_tail=vae.config.clip_length%temporal_ratio
        num_tokens_before_pad=z.shape[2]-pad_tokens
        pad_frames=sum(intra_tail if intra_tail and (num_tokens_before_pad+offset)%tokens_chunk_size==0
                       else temporal_ratio for offset in range(pad_tokens))
        decoded=decoded[:,:,:-pad_frames]
    return decoded
