// Optional complement x -> 255-x coupled to a sign flip of one of the two weights.
// Reuse the released unweighted general-graph matching implementation.
#include "matching.cpp"
extern "C" int safe_reflected(const int8_t* w,int n,int cols,int* out,int64_t* stats,uint8_t* flip){
    if(n<=0||n>16384||cols<=0||int64_t(n)*cols>INT32_MAX)return -1;
    Matching m(n);m.add(w,cols);
    vector<unsigned char> plain=m.forbid;
    vector<unsigned char> impossible(n*n,0),hard(n,0);
    vector<int> pos(n),neg(n),weights(n);
    for(int j=0;j<cols;++j){
        int p=0,z=0;
        for(int i=0;i<n;++i){
            int a=int(w[i*cols+j]);weights[i]=a<0?-a:a;
            if(a>0)pos[p++]=i;
            else if(a<0)neg[z++]=i;
            if(a== -128)hard[i]=1;
        }
        auto crosses=[&](const vector<int>&one,int c1,const vector<int>&two,int c2){
            for(int u=0;u<c1;++u){
                int a=one[u];if(weights[a]<65)continue;
                int t=128-weights[a];
                for(int v=0;v<c2;++v){
                    int b=two[v];
                    if(weights[b]>t)impossible[a*n+b]=impossible[b*n+a]=1;
                }
            }
        };
        crosses(pos,p,neg,z);crosses(neg,z,pos,p);
    }
    for(int a=0;a<n;++a)for(int b=a+1;b<n;b++)
        if(!impossible[a*n+b]&&!(hard[a]&&hard[b]))m.forbid[a*n+b]=m.forbid[b*n+a]=0;
    stats[0]=count(m.forbid.begin(),m.forbid.end(),0)/2;stats[1]=0;
    for(int i=0;i<n;++i)if(count(m.forbid.begin()+n*i,m.forbid.begin()+n*(i+1),0)==0)stats[1]++;
    m.solve();int r=m.result(out);
    fill_n(flip,n,0);
    for(int a=0;a<n;++a){
        int b=out[a];
        if(b>a&&plain[a*n+b]){
            assert(!impossible[a*n+b]);
            int selected=hard[b]?a:b;
            assert(!hard[selected]);
            flip[selected]=1;
        }
    }
    return r;
}
