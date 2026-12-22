// Q4F GPU index and ISI-Diff inverse. No full int32 residual or dense-frame array.
// Read the event count for each pixel.
extern "C" __global__ void counts(
 const unsigned char* wire,const int* order,unsigned* count,int nf,int* error){
 unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=100000)return;
 unsigned p=order[i],n=wire[64+p]|(unsigned(wire[100064+p])<<8);
 count[i]=n;if(n>unsigned(nf))atomicOr(error,1);
}
// Count escape tags in each pixel's tag range.
extern "C" __global__ void count_escape(
 const unsigned char* tags,const unsigned* ends,unsigned* nes,unsigned expected,int* error){
 unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=100000)return;
 unsigned beg=i?ends[i-1]:0,end=ends[i];
 if(end>expected || end<beg){nes[i]=0;atomicOr(error,2);return;}
 unsigned ne=0;for(unsigned j=beg;j<end;j++)ne+=((tags[j>>2]>>(2*(j&3)))&3)==3;
 nes[i]=ne;
}
// Mark the first byte of each escape value.
extern "C" __global__ void escape_flags(
 const unsigned char* esc,unsigned nb,unsigned char* flags,int* error){
 unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=nb)return;
 flags[i]=i==0 || !(esc[i-1]&128);
 if(i==nb-1 && (esc[i]&128))atomicOr(error,4);
}
// Read variable-length residuals from the escape stream.
extern "C" __global__ void parse_escape(
 const unsigned char* esc,unsigned nb,const unsigned char* flags,
 const unsigned* rank,int* values,unsigned expected,int* error){
 unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=nb || !flags[i])return;
 unsigned k=rank[i]-1;if(k>=expected){atomicOr(error,8);return;}
 unsigned long long v=0;unsigned pos=i,n=0,byte=0;
 do{
  if(pos>=nb || n==5){atomicOr(error,16);return;}
  byte=esc[pos++];v|=(unsigned long long)(byte&127)<<(7*n++);
 }while(byte&128);
 if((n>1 && byte==0) || v>0xffffffffULL){atomicOr(error,32);return;}
 long long r=(v&1)?-(long long)(v/2)-1:(long long)(v/2);
 if(r>=-1 && r<=1){atomicOr(error,64);return;}
 values[k]=(int)r;
}
// Check that the decoded counts match the payload header.
extern "C" __global__ void totals(
 const unsigned* ends,const unsigned* escape_ends,const unsigned* rank,
 unsigned nb,unsigned n,unsigned ne,int* error){
 if(threadIdx.x || blockIdx.x)return;
 if(ends[99999]!=n || escape_ends[99999]!=ne || (nb?rank[nb-1]:0)!=ne)
  atomicOr(error,128);
}
// Recover spike times and set their bits in the output frames.
extern "C" __global__ void inverse(
 const unsigned char* tags,const unsigned* ends,const unsigned* escape_ends,
 const int* values,const int* order,const int* last,const unsigned short* prev,
 int* next_last,unsigned short* next_prev,unsigned* output,
 int nf,long long start,int reset,int* error,const int* fatal){
 unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=100000 || *error || *fatal)return;
 unsigned p=order[i],beg=i?ends[i-1]:0,end=ends[i],ep=i?escape_ends[i-1]:0;
 long long l=reset?-1:last[p],previous=reset?0:prev[p];unsigned sign=0;
 for(unsigned j=beg;j<end;j++){
  unsigned tag=(tags[j>>2]>>(2*(j&3)))&3;long long r=0;
  if(tag==3){r=values[ep++];sign=0;}
  else if(tag){sign=(tag-1)^(1-sign);r=sign?-1:1;}
  long long gap=previous+r;
  if(gap<=0 || gap>65535){atomicOr(error,512);return;}
  long long t=(j==beg && (reset || l<0))?start+gap-1:l+gap;
  long long local=t-start;
  if(local<0 || local>=nf || (j>beg && t<=l)){atomicOr(error,1024);return;}
  unsigned byte=(unsigned)local*12500+(249-p/400)*50+((p%400)>>3);
  atomicOr(output+(byte>>2),1U<<(((byte&3)*8)+(p&7)));
  l=t;previous=gap;
 }
 next_last[p]=(int)l;next_prev[p]=(unsigned short)previous;
}
// Carry the interval state into the next superframe after a successful decode.
extern "C" __global__ void commit(
 int* last,unsigned short* prev,const int* next_last,const unsigned short* next_prev,
 long long* position,long long end_frame,int* error,int* fatal){
 unsigned p=blockIdx.x*blockDim.x+threadIdx.x;
 if(*error || *fatal){if(p==0){atomicOr(error,256);atomicExch(fatal,1);}return;}
 if(p<100000){last[p]=next_last[p];prev[p]=next_prev[p];}
 if(p==0)*position=end_frame;
}
