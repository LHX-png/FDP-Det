using System;
using System.IO;
using System.Diagnostics;
using System.Globalization;
public sealed class VideoPermutations {
    sealed class Data {
        public int n, m;
        public int[] flags, mask, isFdp, count;
        public int[][] lo, hi;
        public int[] k = new int[100];
        public double[] f = new double[100];
        public double[] tail;
        public Data(BinaryReader reader) {
            n=reader.ReadInt32(); int len=reader.ReadInt32();
            int[] raw = new int[len];m=0;
            for(int i=0;i<len;i++){raw[i]=reader.ReadInt32();if(raw[i]>=64)m++;}
            int[][] prefix=new int[34][];
            for(int j=0;j<34;j++)prefix[j]=new int[m+1];
            int[] total=new int[34];flags=new int[m];mask=new int[m];isFdp=new int[m];
            int a=0;
            foreach(int v in raw){
                int bit=v&31, model=(v>>5)&1;
                total[2*bit+model]++;
                if(v<64)continue;
                flags[a]=v>>6;mask[a]=1<<bit;isFdp[a]=model<<bit;
                for(int j=0;j<34;j++)prefix[j][a]=total[j];
                a++;
            }
            for(int j=0;j<34;j++)prefix[j][m]=total[j];
            count=new int[m+1];
            for(int t=0;t<=m;t++)for(int j=0;j<34;j++)count[t]+=prefix[j][t];
            lo=combine(prefix,0,8);hi=combine(prefix,8,9);
            tail=new double[n+1];
            for(int i=0;i<100;i++){
                double x=i*0.01;int h=(int)(x*n);
                if(((double)h)/n>x)h--;
                if(((double)(h+1))/n<=x)h++;
                k[i]=h;f[i]=(x-((double)h)/n)/(((double)(h+1))/n-((double)h)/n);
                for(int t=0;t<=h;t++)tail[t]+=(i==0?0.5:1.0)*(1-x)/(1-(double)t/n);
            }
        }
        int[][] combine(int[][] prefix,int s,int bits){
            int[][] r=new int[1<<bits][];
            for(int g=0;g<r.Length;g++){
                int[] ar=r[g]=new int[m+1];
                if(g==0){
                    for(int b=s;b<s+bits;b++)for(int t=0;t<=m;t++)ar[t]+=prefix[b*2][t];
                }else{
                    int b=0;while((g&(1<<b))==0)b++;
                    int[] prev=r[g^(1<<b)],x=prefix[(s+b)*2],y=prefix[(s+b)*2+1];
                    for(int t=0;t<=m;t++)ar[t]=prev[t]+y[t]-x[t];
                }
            }
            return r;
        }
    }
    static double AP(Data d,int[] rank,int np,int len){
        if(np==0)return 0;
        double mx=0, result=d.tail[np]*np/len;
        int z=99;
        while(z>=0 && d.k[z]>=np)z--;
        for(int t=np;t>=1;t--){
            double val=(double)t/rank[t]; if(val>mx)mx=val;
            if(z>=0&&d.k[z]==t-1){
                double left=mx;
                if(rank[t-1]+1==rank[t]){
                    double u=(t==1?1.0:(double)(t-1)/rank[t-1]);if(u>left)left=u;
                }
                do {
                    result+=(z==0?0.5:1.0)*(left+(mx-left)*d.f[z]);z--;
                }while(z>=0&&d.k[z]==t-1);
            }
        }
        return result*0.01;
    }
    public static void Run(string dir,int num){
        CultureInfo.CurrentCulture=CultureInfo.InvariantCulture;
        var sw=Stopwatch.StartNew();
        Data[] data=new Data[10];
        using(var stream=new BinaryReader(File.OpenRead(Path.Combine(dir,"rank.bin")))){
            for(int i=0;i<10;i++)data[i]=new Data(stream);
        }
        int[][] ranks=new int[20][];
        int[] amt=new int[20];
        for(int i=0;i<20;i++)ranks[i]=new int[8000];
        double[] scores=new double[4];
        using(var writer=new StreamWriter(Path.Combine(dir,"perms"+num+".csv"))){
            writer.WriteLine("swap_mask,a50,b50,a5095,b5095");
            for(int pass=0;pass<num;pass++){
                int g=(pass>>8)|((pass&255)<<8);
                Array.Clear(scores,0,4);
                foreach(Data dataRow in data){
                    var d=dataRow;
                    Array.Clear(amt,0,20);
                    var left=d.lo[g&255];var right=d.hi[g>>8];
                    int m=d.m;
                    for(int j=0;j<m;j++){
                        int r=left[j]+right[j];
                        int st=0;
                        if((d.mask[j]&g)!=d.isFdp[j]){st=10;r=d.count[j]-r;}
                        int flag=d.flags[j];
                        while(flag!=0){
                            if((flag&1)!=0)ranks[st][++amt[st]]=r;
                            st++;flag>>=1;
                        }
                    }
                    int n=left[m]+right[m];
                    for(int c=0;c<2;c++){
                        int j0=c*10;
                        for(int i=j0;i<j0+10;i++){
                            double v=AP(d,ranks[i],amt[i],c==0?n:d.count[m]-n);
                            if(i==j0)scores[c]+=v*10;
                            scores[c+2]+=v;
                        }
                    }
                }
                writer.WriteLine("{0},{1:R},{2:R},{3:R},{4:R}",g,scores[0],scores[1],scores[2],scores[3]);
                if(pass==0)Console.WriteLine("Observed {0}",string.Join(" ",scores));
                if((pass+1)%8192==0){writer.Flush();Console.WriteLine("{0} complementary pairs in {1:F2} s",pass+1,sw.Elapsed.TotalSeconds);}
            }
        }
        Console.WriteLine("Finished {0} pairs in {1:F3} s",num,sw.Elapsed.TotalSeconds);
    }
}
