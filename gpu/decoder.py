"""GPU workspace ring and an independent, bounded pinned output pool."""
from dataclasses import dataclass, replace
import struct
import time
import numpy as np
import cupy as cp
from pathlib import Path
from codec.config import tile_pixel_order
from container.payload import payload_header

CUDA = Path(__file__).with_name("decode.cu").read_text(encoding='utf-8')
K = {name:cp.RawKernel(CUDA,name) for name in
     ('counts','count_escape','escape_flags','parse_escape','totals','inverse','commit')}
BODY=200136


def pinned(n, dtype=np.uint8):
    dt=np.dtype(dtype)
    owner=cp.cuda.alloc_pinned_memory(int(n)*dt.itemsize)
    return np.frombuffer(owner,dt,count=int(n))


@dataclass
class Slot:
    host_input: object
    wire: object
    host_output: object
    output: object
    count: object
    ends: object
    nes: object
    escape_ends: object
    flags: object
    rank: object
    values: object
    error: object
    host_error: object
    h0: object
    uploaded: object
    k0: object
    indexed: object
    emitted: object
    d0: object
    ready: object
    reuse_ready: object=None


@dataclass
class Ticket:
    owner: object
    slot: Slot
    size: int
    sf_start: int
    lease: object
    generation: int

    def view(self):
        if self.lease.generation != self.generation:
            raise RuntimeError('output ticket already recycled')
        self.slot.ready.synchronize()
        error=int(self.slot.host_error[0])
        if error:
            self.owner.failed=True
            raise ValueError(f'GPU R4F validation failed: status={error}, start={self.sf_start}')
        return memoryview(self.slot.host_output[:self.size])

    def timing(self):
        if self.lease.generation != self.generation:
            raise RuntimeError('output ticket already recycled')
        self.slot.ready.synchronize()
        s=self.slot
        return dict(h2d_event_s=cp.cuda.get_elapsed_time(s.h0,s.uploaded)/1000,
            gpu_index_event_s=cp.cuda.get_elapsed_time(s.k0,s.indexed)/1000,
            gpu_inverse_event_s=cp.cuda.get_elapsed_time(s.indexed,s.emitted)/1000,
            d2h_event_s=cp.cuda.get_elapsed_time(s.d0,s.ready)/1000)


@dataclass
class HostOutput:
    data: object
    error: object
    events: tuple
    future: object = None
    generation: int = 0
    outstanding: bool = False


class GPUDecoder:
    def __init__(self, max_wire_bytes, geometry, *, slots, host_buffers):
        if max_wire_bytes<BODY:raise ValueError('invalid GPU capacity')
        self.geometry=geometry;self.capacity=int(max_wire_bytes)
        self.compute=cp.cuda.Stream(non_blocking=True)
        self.h2d=cp.cuda.Stream(non_blocking=True)
        self.d2h=cp.cuda.Stream(non_blocking=True)
        self.order=cp.asarray(tile_pixel_order(geometry.tile_size),dtype=cp.int32)
        self.last=cp.empty(100000,cp.int32);self.prev=cp.empty(100000,cp.uint16)
        self.next_last=cp.empty_like(self.last);self.next_prev=cp.empty_like(self.prev)
        self.position=cp.empty(1,cp.int64);self.fatal=cp.empty(1,cp.int32)
        self.slots=[]
        out_size=geometry.sf_frames*12500
        for _ in range(slots):
            ev=lambda:cp.cuda.Event()
            self.slots.append(Slot(pinned(self.capacity),cp.empty(self.capacity,cp.uint8),
                None,cp.empty(out_size,cp.uint8),
                cp.empty(100000,cp.uint32),cp.empty(100000,cp.uint32),
                cp.empty(100000,cp.uint32),cp.empty(100000,cp.uint32),
                cp.empty(self.capacity,cp.uint8),cp.empty(self.capacity,cp.uint32),
                cp.empty(self.capacity,cp.int32),cp.empty(1,cp.int32),None,
                ev(),ev(),ev(),ev(),ev(),ev(),ev()))
            # Slot reuse uses a separate event, never a host-lease event that
            # another GPU slot could record after the writer returns the lease.
            self.slots[-1].reuse_ready=cp.cuda.Event(disable_timing=True)
        self._slot_submitted=[False]*slots
        self.host_outputs=[HostOutput(pinned(out_size),pinned(1,np.int32),
                            tuple(cp.cuda.Event() for _ in range(7)))
                           for _ in range(host_buffers)]
        self._output_index=0
        self.last_submit_waits={}
        cp.cuda.get_current_stream().synchronize()
        self.reset_scene()

    def reset_scene(self, start_frame=0):
        for output in self.host_outputs:
            if output.future is not None:
                try:output.future.result()
                except Exception:pass  # explicit reset clears a previously reported failure
        for stream in (self.h2d,self.compute,self.d2h):stream.synchronize()
        with self.compute:
            self.last.fill(-1);self.prev.fill(0);self.position.fill(start_frame);self.fatal.fill(0)
        self.compute.synchronize()
        self.next_submit_frame=int(start_frame);self.failed=False
        for output in self.host_outputs:
            output.future=None
            output.generation+=1
            output.outstanding=False
        self._output_index=0
        self._slot_submitted=[False]*len(self.slots)

    def submit(self, payload, record=None, slot=None):
        if self.failed:raise ValueError('GPU decoder failed; explicit reset required')
        slot=self.slots[self._output_index % len(self.slots)] if slot is None else slot
        slot_index=next((i for i,s in enumerate(self.slots) if slot is s),None)
        if slot_index is None:raise ValueError('foreign GPU slot')
        lease=self.host_outputs[self._output_index % len(self.host_outputs)]
        t=time.perf_counter()
        if lease.outstanding and lease.future is None:
            raise RuntimeError('host output still owned; register a consumer future or release its ticket')
        if lease.future is not None:
            try:lease.future.result()
            except Exception:
                self.failed=True
                raise
        host_wait=time.perf_counter()-t
        t=time.perf_counter()
        # Protect this workspace and its input staging until its own D2H ends.
        if self._slot_submitted[slot_index]:slot.reuse_ready.synchronize()
        self.last_submit_waits=dict(host_output_reuse_wait_s=host_wait,
                                   gpu_slot_reuse_wait_s=time.perf_counter()-t)
        # Check the payload before copying it to the GPU.
        h=payload_header(payload,self.geometry)
        start=self.next_submit_frame;nf=h['frames'];n=h['events'];ne=h['escapes']
        if start<0 or start+nf>2147483647:raise ValueError('absolute frame overflow')
        if record is not None and (record.start_frame!=start or record.frame_count!=nf or record.is_reset!=h['reset']):
            raise ValueError('record/payload/state mismatch')
        sizes=struct.unpack_from('<9Q',payload,200064);nt,nb=sizes[0],sizes[8]
        if any(sizes[1:8]) or nt!=(n+3)//4 or BODY+nt+nb!=len(payload):
            raise ValueError('invalid descriptor')
        if n%4 and nt and payload[BODY+nt-1]>>(2*(n%4)):
            raise ValueError('nonzero tag padding')
        if len(payload)>self.capacity or nb>self.capacity:raise ValueError('GPU capacity exceeded')
        lease.generation+=1
        lease.future=None
        lease.outstanding=True
        slot.host_output=lease.data;slot.host_error=lease.error
        # Events belong to the ticket, so later submissions cannot overwrite
        # timing/ready metadata while the ordered writer still holds a ticket.
        for name,event in zip(('h0','uploaded','k0','indexed','emitted','d0','ready'),lease.events):
            setattr(slot,name,event)
        raw=np.frombuffer(payload,np.uint8)
        slot.host_input[:raw.size]=raw
        rt=cp.cuda.runtime
        slot.h0.record(self.h2d)
        rt.memcpyAsync(slot.wire.data.ptr,slot.host_input.ctypes.data,raw.size,
                       rt.memcpyHostToDevice,self.h2d.ptr)
        slot.uploaded.record(self.h2d)
        with self.compute:
            self.compute.wait_event(slot.uploaded);slot.k0.record(self.compute)
            slot.error.fill(0)
            # Find each pixel's range in the tag and escape streams.
            tags=slot.wire[BODY:BODY+nt];esc=slot.wire[BODY+nt:BODY+nt+nb]
            K['counts']((391,),(256,),(slot.wire,self.order,slot.count,np.int32(nf),slot.error))
            cp.cumsum(slot.count,dtype=cp.uint32,out=slot.ends)
            K['count_escape']((391,),(256,),(tags,slot.ends,slot.nes,np.uint32(n),slot.error))
            cp.cumsum(slot.nes,dtype=cp.uint32,out=slot.escape_ends)
            if nb:
                K['escape_flags'](((nb+255)//256,),(256,),(esc,np.uint32(nb),slot.flags,slot.error))
                cp.cumsum(slot.flags[:nb],dtype=cp.uint32,out=slot.rank[:nb])
                K['parse_escape'](((nb+255)//256,),(256,),
                    (esc,np.uint32(nb),slot.flags,slot.rank,slot.values,np.uint32(ne),slot.error))
            K['totals']((1,),(1,),
                (slot.ends,slot.escape_ends,slot.rank,np.uint32(nb),np.uint32(n),np.uint32(ne),slot.error))
            slot.indexed.record(self.compute)
            # Rebuild the packed frames and save the next interval state.
            slot.output[:nf*12500].fill(0)
            K['inverse']((391,),(256,),
                (tags,slot.ends,slot.escape_ends,slot.values,self.order,self.last,self.prev,
                 self.next_last,self.next_prev,slot.output,np.int32(nf),np.int64(start),
                 np.int32(h['reset']),slot.error,self.fatal))
            K['commit']((391,),(256,),
                (self.last,self.prev,self.next_last,self.next_prev,self.position,
                 np.int64(start+nf),slot.error,self.fatal))
            slot.emitted.record(self.compute)
        # Copy the packed frames and decoder status back to the host.
        self.d2h.wait_event(slot.emitted);slot.d0.record(self.d2h)
        rt.memcpyAsync(slot.host_output.ctypes.data,slot.output.data.ptr,nf*12500,
                       rt.memcpyDeviceToHost,self.d2h.ptr)
        rt.memcpyAsync(slot.host_error.ctypes.data,slot.error.data.ptr,4,
                       rt.memcpyDeviceToHost,self.d2h.ptr)
        slot.ready.record(self.d2h)
        slot.reuse_ready.record(self.d2h)
        self._slot_submitted[slot_index]=True
        self.next_submit_frame=start+nf
        self._output_index+=1
        return Ticket(self,replace(slot),nf*12500,start,lease,lease.generation)

    def completed_frames(self):
        with self.compute:
            self.compute.synchronize()
            return int(self.position.get()[0])

    def capacities(self):
        slots=self.slots
        device=sum(x.nbytes for x in (self.order,self.last,self.prev,self.next_last,self.next_prev,self.position,self.fatal))
        device+=sum(sum(getattr(s,k).nbytes for k in ('wire','output','count','ends','nes','escape_ends','flags','rank','values','error')) for s in slots)
        host=sum(s.host_input.nbytes for s in slots)
        host+=sum(o.data.nbytes+o.error.nbytes for o in self.host_outputs)
        return dict(device_array_capacity_bytes=device,pinned_array_capacity_bytes=host)
