#pragma once
#include "quartet.hpp"
namespace nightjar::quartet {
// Four-byte metadata entries are little endian. The directory for the 30
// material classes occupies the first 128 bytes. Identical tiles share data.
static inline U32 fetch(const U8* data,int index){
 U32 v;memcpy(&v,data+index*4,sizeof v);return v;
}
inline int unpack(const U8* data,Code ref){
 const int base=int(fetch(data,ref.kind));
 const U8* tile=data+fetch(data,base+(ref.index>>6));
 const int width=tile[0],n=ref.index&63;
 if(width==0)return Result(tile[1]);
 if(width==8)return Result(tile[1+n]);
 const U8* packed=tile+1+(1<<width);
 const int shift=width*n;
 U16 bits;memcpy(&bits,packed+(shift>>3),sizeof bits);
 return int(Result(tile[1+((bits>>(shift&7))&((1<<width)-1))]));
}
}
