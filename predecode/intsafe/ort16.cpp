// An optional local ORT CPU operator that fuses the gather, multiply and compensation.
// The input format is private to intsafe.fused. Requires AVX2, ORT C API version 18+.
#include "onnxruntime_c_api.h"
#include <new>
#include <limits>
#include <vector>
#include <mutex>
#include <stdexcept>
#include <string>
#include <algorithm>
#include <cstdint>

extern "C" int int8_gemm(const uint8_t*,int,int,int,int32_t*,int,const int*,const int*,const uint8_t*,
              const int8_t*,const int32_t*,const int32_t*,int,uint8_t*,int32_t*,int,int);
namespace {
using std::vector;
struct Input {
    void* data=nullptr;
    vector<int64_t> shape;
    size_t size=0;
};
struct Call {
    const OrtApi* api;
    OrtKernelContext* ctx;
    void status(OrtStatus* s){
        if(!s)return;
        std::string message(api->GetErrorMessage(s));api->ReleaseStatus(s);
        throw std::runtime_error(message);
    }
    void require(bool test,const char* msg){if(!test)throw std::invalid_argument(msg);}
    Input input(size_t n){
        const OrtValue* v=nullptr;
        status(api->KernelContext_GetInput(ctx,n,&v));
        require(v!=nullptr,"Missing required input");
        Input ret;
        OrtTensorTypeAndShapeInfo* meta=nullptr;
        status(api->GetTensorTypeAndShape(v,&meta));
        try{
            size_t dim;
            status(api->GetDimensionsCount(meta,&dim));
            ret.shape.resize(dim);
            if(dim)status(api->GetDimensions(meta,ret.shape.data(),dim));
            status(api->GetTensorShapeElementCount(meta,&ret.size));
        }catch(...){api->ReleaseTensorTypeAndShapeInfo(meta);throw;}
        api->ReleaseTensorTypeAndShapeInfo(meta);
        status(api->GetTensorMutableData(const_cast<OrtValue*>(v),&ret.data));
        return ret;
    }
    void run(){
        const auto a=input(0),zero=input(1),lens=input(2),perm=input(3),mask=input(4),
                   panel=input(5),bias=input(6),sum=input(7),cfg=input(8);
        require(!a.shape.empty()&&zero.size==1&&cfg.size==5,"Invalid plane description");
        auto info=static_cast<int*>(cfg.data);
        int k=info[0],n=info[1],step=info[2],way=info[3],lanes=info[4];
        require(k>0&&k<=16384&&n>0&&n<=65536&&a.shape.back()==k,"Incorrect matrix shape");
        require(a.size%k==0&&a.size/k>0&&a.size/k<=16384,"Incorrect activation shape");
        require(step>=16&&step<=16384&&step%16==0&&way>=0&&way<=4&&lanes>=1&&lanes<=5,"Incorrect tile header");
        require(lens.size==size_t((n+step-1)/step),"Invalid tile count");
        auto lengths=static_cast<int*>(lens.data);
        auto ix=static_cast<int*>(perm.data);
        size_t bytes=0,entries=0,padded=0;
        int widest=0;
        for(int j=0;j<n;j+=step){
            int d=lengths[j/step];
            require(d>=k&&d<=2*k+4&&d%4==0&&(way==1||way==2||d==k),"Invalid reduction dimension");
            widest=std::max(widest,d);
            const int z=(std::min(n-j,step)+15)&~15;
            entries+=d;padded+=z;bytes+=size_t(z)*d;
        }
        require(entries==perm.size&&entries==mask.size&&panel.size==bytes&&bias.size==padded&&sum.size==padded,
                "Invalid packed input dimensions");
        for(size_t i=0;i<entries;++i)require(ix[i]>=0&&ix[i]<k,"Channel outside the input matrix");
        auto adjust=static_cast<int32_t*>(bias.data);auto totals=static_cast<int32_t*>(sum.data);
        for(size_t i=0;i<padded;++i)
            require(totals[i]>=-128*k&&totals[i]<=127*k&&int64_t(adjust[i])>=-128LL*255*k&&
                    int64_t(adjust[i])<=127LL*255*k,"Correction outside supported range");
        int m=int(a.size/k);int az=*static_cast<uint8_t*>(zero.data);
        auto out_dims=a.shape;out_dims.back()=n;
        OrtValue* y=nullptr;
        status(api->KernelContext_GetOutput(ctx,0,out_dims.data(),out_dims.size(),&y));
        void* data=nullptr;status(api->GetTensorMutableData(y,&data));
        vector<uint8_t> work(lanes*widest);
        vector<int32_t> column(step);
        int code=int8_gemm(static_cast<uint8_t*>(a.data),m,k,n,static_cast<int32_t*>(data),step,lengths,ix,
                    static_cast<uint8_t*>(mask.data),static_cast<int8_t*>(panel.data),adjust,totals,az,
                    work.data(),column.data(),way,lanes);
        require(!code,"Unexpected kernel return code");
    }
};
OrtCustomOp build(){
    OrtCustomOp op{};
    op.version=ORT_API_VERSION;
    op.GetName=[](const OrtCustomOp*)->const char*{return "PairedGemm";};
    op.GetExecutionProviderType=[](const OrtCustomOp*)->const char*{return "CPUExecutionProvider";};
    op.GetInputTypeCount=[](const OrtCustomOp*)->size_t{return 9;};
    op.GetInputType=[](const OrtCustomOp*,size_t i)->ONNXTensorElementDataType{
        if(i==0||i==1||i==4)return ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
        if(i==5)return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8;
        return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32;
    };
    op.GetOutputTypeCount=[](const OrtCustomOp*)->size_t{return 1;};
    op.GetOutputType=[](const OrtCustomOp*,size_t){return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32;};
    op.GetInputCharacteristic=op.GetOutputCharacteristic=[](const OrtCustomOp*,size_t){
        return INPUT_OUTPUT_REQUIRED;
    };
    op.GetInputMemoryType=[](const OrtCustomOp*,size_t){return OrtMemTypeDefault;};
    op.CreateKernelV2=[](const OrtCustomOp*,const OrtApi* api,const OrtKernelInfo*,void** k)->OrtStatusPtr{
        *k=const_cast<OrtApi*>(api);return nullptr;
    };
    op.KernelDestroy=[](void*){};
    op.KernelComputeV2=[](void* kernel,OrtKernelContext* ctx)->OrtStatusPtr{
        auto api=static_cast<const OrtApi*>(kernel);
        try{
            Call c{api,ctx};c.run();return nullptr;
        }catch(const std::exception& e){return api->CreateStatus(ORT_FAIL,e.what());}
        catch(...){return api->CreateStatus(ORT_FAIL,"PairedGemm error");}
    };
    return op;
}
}
extern "C" ORT_EXPORT OrtStatus* ORT_API_CALL RegisterCustomOps(OrtSessionOptions* so,const OrtApiBase* api_base){
    const OrtApi* api=api_base->GetApi(ORT_API_VERSION);
    static OrtCustomOp op=build();
    // ORT expects the descriptor and domain to outlive every session.
    static OrtCustomOpDomain* domain=nullptr;
    static std::mutex guard;
    std::lock_guard<std::mutex> lock(guard);
    if(!domain){
        OrtCustomOpDomain* fresh=nullptr;
        if(OrtStatus* status=api->CreateCustomOpDomain("lab.pairwise",&fresh))return status;
        if(OrtStatus* status=api->CustomOpDomain_Add(fresh,&op)){
            api->ReleaseCustomOpDomain(fresh);return status;
        }
        domain=fresh;
    }
    return api->AddCustomOpDomain(so,domain);
}
