#include <cstdio>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <array>
#include <iostream>
#include <string>
#include <string_view>
// Read tab-separated lines. Require every column, select only local accelerations and gyro axes.
int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    std::string raw;
    size_t n=0;
    while (std::getline(std::cin,raw)){
        if (raw.empty()) continue;
        const char* p=raw.c_str();
        const char* end=p+raw.size();
        double stamp=0;
        std::array<float,56> buf;
        int idx=1;
        for(int j=0;j<120;++j){
            while(p<end && static_cast<unsigned char>(*p)<=32) ++p;
            if(p==end){std::cerr<<"short line "<<n<<" col "<<j<<"\n";return 1;}
            if(j<2 || j==119 || (j-2)%13<6){
                double v=0;
                if(*p=='+')++p;
                auto result=std::from_chars(p,end,v);
                if(result.ec!=std::errc()){std::cerr<<"number error line "<<n<<" field "<<j<<"\n";return 2;}
                p=result.ptr;
                if(j==0)stamp=v;
                else if(j==1)buf[0]=float(stamp+v*1e-6);
                else buf[idx++]=float(v);
            }else while(p<end && static_cast<unsigned char>(*p)>32) ++p;
        }
        while(p<end && static_cast<unsigned char>(*p)<=32) ++p;
        if(p!=end || idx!=56){std::cerr<<"long line "<<n<<"\n";return 3;}
        if(fwrite(buf.data(),sizeof(float),56,stdout)!=56)return 4;
        ++n;
    }
}
