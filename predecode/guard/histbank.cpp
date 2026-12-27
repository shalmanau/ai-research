// Write sorted variable-length empirical distributions. Each row is 16 bytes.
#include "draft.hpp"
using namespace by;
int main(int argc,char**argv){
    if(argc!=3)throw runtime_error("BANK.bin SPARSE.bin");
    ofstream out(argv[2],ios::binary);
    for(int order=1;order<=3;order++){
        ifstream f(argv[1],ios::binary);if(!f)throw runtime_error("bank file");
        vector<Pair> all;all.reserve(9000000);
        Sample s;
        U valid=(U(1)<<(bits*order))-1;
        while(s.read(f)){
            U u=0;
            for(int i=0;i<int(s.x.size());i++){
                if(i>=int(s.p)&&i>=order)all.push_back({u&valid,s.x[i]});
                u=push(u,s.x[i]);
            }
        }
        sort(all.begin(),all.end());
        int groups=0,rows=0;
        vector<pair<int,int>> buf;
        for(int i=0,end=int(all.size());i<end;){
            buf.clear();const auto key=all[i].key;int j=i;
            while(j<end&&all[j].key==key){
                int first=j++;
                while(j<end&&all[j].key==key&&all[j].token==all[first].token)j++;
                buf.emplace_back(first-j,all[first].token);
            }
            int total=j-i;i=j;
            if(total<2)continue;
            int n=min(16,int(buf.size()));
            partial_sort(buf.begin(),buf.begin()+n,buf.end());
            out.write((char*)&key,8);out.write((char*)&total,4);out.write((char*)&n,4);
            for(int h=0;h<n;h++){
                int tok=buf[h].second,c=-buf[h].first;
                out.write((char*)&tok,4);out.write((char*)&c,4);
            }
            groups++;rows+=n;
        }
        cerr<<"order "<<order<<" rows "<<all.size()<<" total contexts "<<groups<<" entries "<<rows<<endl;
    }
    out.close();if(!out)throw runtime_error("CM table");
}
