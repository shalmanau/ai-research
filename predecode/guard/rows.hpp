#pragma once
#include "draft.hpp"
namespace by {
struct Row{
    U key_;
    int match;
    Line early,recent,deep,repeat,bank,always,fused,shorter;
};
vector<Row> prepare(const Sample &s,const Bank&bank,int width){
    vector<Row> a(s.r);
    History H(s.x.data());
    for(unsigned i=0;i<s.p;i++)H.feed(i);
    for(int u=0;u<int(s.r);u++){
        int t=s.p+u;
        Pick p=H.find(t);
        U k=key(s.x.data(),t);
        auto &v=a[u];
        v.key_=k;v.match=p.length;
        v.early=H.copy(p.first,t,width);v.recent=H.copy(p.recent,t,width);
        v.deep=H.copy(p.deep,t,width);v.repeat=H.copy(p.deep,t,width,true);
        v.bank=bank.extend(k,{},width);v.always=bank.extend(k,v.deep,width);
        v.shorter=bank.extend(k,{},width,5);
        auto info=bank.next(k);
        bool use=p.length>=3||info.token<0||(p.length==2&&info.confidence()<.64)
                 ||(p.length==1&&info.confidence()<.20);
        v.fused=use?v.always:v.bank;
        H.feed(t);
    }
    return a;
}
const Line& pick(const Row&r,const string& name){
    if(name=="fused")return r.fused;
    if(name=="always")return r.always;
    if(name=="recent")return r.recent;
    if(name=="first")return r.early;
    if(name=="deep"||name=="deep_all")return r.deep;
    if(name=="repeat")return r.repeat;
    if(name=="bank")return r.bank;
    if(name=="shorter")return r.shorter;
    throw runtime_error("proposal");
}
vector<int> original(const Sample &s,const vector<Row> &a,const string& name){
    vector<int> ref(s.r);
    int round=0;
    for(int u=0;u<int(s.r);){
        auto&b=pick(a[u],name);
        ++round;
        int n=min(int(s.r)-u,b.hits(s.x.data()+s.p+u,s.r-u)+1);
        for(int i=0;i<n;++i)ref[u++]=round;
    }
    return ref;
}
}
