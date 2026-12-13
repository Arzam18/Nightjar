// Packed contacts and local pawn formations. Only a thin portion of the
// feature transformer consumes these interactions. The rest reuses the
// normal two- or three-row updates at search time.
#define SX 128
#ifdef NJ_SWIFT
#define LINKS 2304
#define PAIRS 0
#elif defined(NJ_ANGLES) && defined(NJ_XRAY)
#define LINKS 43776
#define PAIRS 36864
#elif defined(NJ_ANGLES)
#define LINKS 39168
#define PAIRS 36864
#elif defined(NJ_XRAY)
#define LINKS 16128
#define PAIRS 9216
#else
#define LINKS 11520
#define PAIRS 9216
#endif
#define DD 16
#define EE 32
#define AUX (T+SX*LINKS)
#define OUTER (AUX+OB*H*DD)
#define TWO (OUTER+OB*DD)
#define TBIAS (TWO+OB*EE*EE)
#define THREE (TBIAS+OB*EE)
#define LIMIT (THREE+OB*EE)
extern "C" {
__constant__ unsigned long long between[4096];
__constant__ unsigned short touch[4096];
}
struct Contact {
 unsigned long long occ;
 int pcs[32],sq[32],n;
 int wm,bm,stm;
 unsigned count;
 unsigned short row[2][384];
};
__device__ __forceinline__ int other(int p){return p<6?p+6:p-6;}
__device__ __forceinline__ int duo(int x,int y,int u,int v){
 if((x&7)>(y&7)||((x&7)==(y&7)&&x>y)){
   int z=y;y=x;x=z;z=v;v=u;u=z;
 }
 return PAIRS+((((x&7)*2+((x&7)!=(y&7)))*6+((x>>3)-1))*6+((y>>3)-1))*4+2*u+v;
}
__device__ __forceinline__ void record(Contact& s,int a,int b){
 const unsigned k=atomicAdd(&s.count,1u);
 s.row[s.stm][k]=a;s.row[s.stm^1][k]=b;
}
#ifdef NJ_ANGLES
// Four direction classes for a directed contact. For lines along a
// file/rank the four compass directions get separate classes. Diagonal
// and knight attacks are grouped by quadrant. Canonicalize first.
__device__ __forceinline__ int direction(int a,int b){
 int x=(b&7)-(a&7),y=(b>>3)-(a>>3);
 if(x==0)return y>0?0:1;
 if(y==0)return x>0?2:3;
 return (x>0)+2*(y>0);
}
#endif
__device__ void gather(Contact& s){
 int t=threadIdx.x;
 for(int j=t;j<s.n*s.n;j+=256){
    int x=j/s.n,y=j-x*s.n;
    if(x==y)continue;
    int p=s.pcs[x],q=s.pcs[y],a=s.sq[x],b=s.sq[y],key=a*64+b;
#ifndef NJ_SWIFT
    if((touch[key]&(1<<p))&&!(s.occ&between[key])){
       int u=(p*12+q)*64+(b^s.wm),v=(other(p)*12+other(q))*64+(b^s.bm);
#ifdef NJ_ANGLES
       u+=9216*direction(a^s.wm,b^s.wm);
       v+=9216*direction(a^s.bm,b^s.bm);
#endif
       record(s,u,v);
    }
#ifdef NJ_XRAY
    if(q%6==5&&p/6!=q/6&&p%6>=2&&p%6<=4&&(touch[key]&(1<<p))){
       unsigned long long obstruction=s.occ&between[key];
       if(__popcll(obstruction)==1){
          int k=__ffsll(obstruction)-1;
          int occupant=s.pcs[__popcll(s.occ&(obstruction-1))];
          int u=(p%6-2+3*(p/6))*12+occupant;
          int v=(p%6-2+3*(1-p/6))*12+other(occupant);
          record(s,PAIRS+2304+64*u+(k^s.wm),PAIRS+2304+64*v+(k^s.bm));
       }
    }
#endif
#endif
    if(x<y&&p%6==0&&q%6==0&&abs((a&7)-(b&7))<=1){
       record(s,duo(a^s.wm,b^s.wm,p/6,q/6),duo(a^s.bm,b^s.bm,1-p/6,1-q/6));
    }
 }
 __syncthreads();
}
struct Hidden{
 float sums[DD][8],z[DD],h[EE],zz[EE],h2[EE],g2[EE],g1[DD],value;
};
template<bool Q> __device__ void deepValue(Hidden& block,const float* w,int head,float* u,float* v,float* pairs){
 const int id=threadIdx.x;
 #pragma unroll
 for(int i=0;i<GROUP/2;i++){
  if constexpr(Q){
   // Quantized validation only. Recover both integers before pairing or a
   // near half-unit product (2*128) can round the wrong way due to float
   // summation. For all 0..255 a,b, (a*b+255)/512 using integer division
   // exactly equals rounding 127*a*b/(255*255) to the nearest integer.
   const int a=__float2int_rn(accum(u[i])*255.f),b=__float2int_rn(accum(u[i+GROUP/2])*255.f);
   const int c=__float2int_rn(accum(v[i])*255.f),d=__float2int_rn(accum(v[i+GROUP/2])*255.f);
   pairs[i]=((a*b+255)>>9)*(1.f/127.f);
   pairs[i+GROUP/2]=((c*d+255)>>9)*(1.f/127.f);
  }else{
   pairs[i]=quant(accum(u[i])*accum(u[i+GROUP/2]),127.f);
   pairs[i+GROUP/2]=quant(accum(v[i])*accum(v[i+GROUP/2]),127.f);
  }
 }
 for(int j=0;j<DD;j++){
   const int off=AUX+(head*DD+j)*H+id;
   float val=0;
   #pragma unroll
   for(int i=0;i<GROUP;i++)val+=w[off+THREADS*i]*pairs[i];
   val=sumlane(val);
   if((id&31)==0)block.sums[j][id>>5]=val;
 }
 __syncthreads();
 if(id<DD){
   float z=w[OUTER+head*DD+id];
   #pragma unroll
   for(int j=0;j<8;j++)z+=block.sums[id][j];
   float x=accum(z);
   block.z[id]=z;block.h[id]=x;block.h[id+DD]=x*x;
 }
 __syncthreads();
 if(id<EE){
   float z=w[TBIAS+head*EE+id];
   #pragma unroll
   for(int j=0;j<EE;j++)z+=w[TWO+(head*EE+j)*EE+id]*block.h[j];
   float x=accum(z);
   block.zz[id]=z;block.h2[id]=x;
   float total=sumlane(x*w[THREE+head*EE+id]);
   if(id==0)block.value=total;
 }
 __syncthreads();
}
__device__ void deepGradient(Hidden& block,const float* w,int head,const float* pairs,float* grad,float slope,float* du,float* dv,const float* u,const float* v){
 const int id=threadIdx.x;
 if(id<EE){
   const int k=THREE+head*EE+id;
   float g=slope*w[k];
   if(block.h2[id]>0.f)atomicAdd(grad+k,slope*block.h2[id]);
   if(block.zz[id]<=0.f||block.zz[id]>=1.f)g=0;
   block.g2[id]=g;
   if(g)atomicAdd(grad+TBIAS+head*EE+id,g);
 }
 __syncthreads();
 #pragma unroll
 for(int j=id;j<EE*EE;j+=THREADS){
   float z=block.g2[j%EE]*block.h[j/EE];
   if(z)atomicAdd(grad+TWO+head*EE*EE+j,z);
 }
 if(id<DD){
    float x=block.h[id],g=0;
    if(x>0.f&&x<1.f){
       #pragma unroll
       for(int j=0;j<EE;j++){
         int k=TWO+(head*EE+id)*EE+j;
         g+=block.g2[j]*(w[k]+2.f*x*w[k+DD*EE]);
       }
       atomicAdd(grad+OUTER+head*DD+id,g);
    }
    block.g1[id]=g;
 }
 __syncthreads();
 float z[GROUP]={};
 for(int k=0;k<DD;k++){
   float g=block.g1[k];
   if(g){
     #pragma unroll
     for(int j=0;j<GROUP;j++){
       int i=AUX+H*(head*DD+k)+THREADS*j+id;
       z[j]+=g*w[i];
       if(pairs[j])atomicAdd(grad+i,g*pairs[j]);
     }
   }
 }
 #pragma unroll
 for(int i=0;i<GROUP;i++){
   const int p=i%(GROUP/2);
   du[i]=z[p]*accum(u[(i+GROUP/2)%GROUP]);dv[i]=z[p+GROUP/2]*accum(v[(i+GROUP/2)%GROUP]);
 }
}
