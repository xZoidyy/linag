#include "linag.hpp"

// ---------------- Base ----------------
Base::Base(int rows, int cols) : m(rows), n(cols), matrixX(rows, std::vector<double>(cols, 0.0)) {}
int Base::rows() const { return m; }
int Base::cols() const { return n; }
void Base::set(int i, int j, double val) { matrixX[i][j] = val; }
double Base::get(int i, int j) const { return matrixX[i][j]; }

void Base::print() const {
    std::cout << std::fixed << std::setprecision(3);
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            double val = matrixX[i][j];
            if (std::abs(val) < precision) val = 0.0;
            std::cout << val << "  ";
        }
        std::cout << std::endl;
    }
}

// ---------------- vec ----------------
vec::vec(const std::vector<double> &v) : Base(v.size(), 1) {
    for (int i = 0; i < m; i++) matrixX[i][0] = v[i];
}
vec::vec(int size) : Base(size, 1) {}

vec vec::operator+(const vec &other) const {
    if (m != other.m) throw std::invalid_argument("Vectors must have same size for +");
    std::vector<double> result(m);
    for (int i = 0; i < m; i++) result[i] = matrixX[i][0] + other.matrixX[i][0];
    return vec(result);
}
vec vec::operator-(const vec &other) const {
    if (m != other.m) throw std::invalid_argument("Vectors must have same size for -");
    std::vector<double> result(m);
    for (int i = 0; i < m; i++) result[i] = matrixX[i][0] - other.matrixX[i][0];
    return vec(result);
}
vec vec::operator*(double scalar) const {
    std::vector<double> result(m);
    for (int i = 0; i < m; i++) result[i] = matrixX[i][0] * scalar;
    return vec(result);
}
double vec::norm() const {
    double sum = 0.0;
    for (int i = 0; i < m; i++) sum += matrixX[i][0] * matrixX[i][0];
    return std::sqrt(sum);
}

// ---------------- vecT ----------------
vecT::vecT(const std::vector<double> &v) : Base(1, v.size()) {
    for (int j = 0; j < n; j++) matrixX[0][j] = v[j];
}
vecT::vecT(int size) : Base(1, size) {}

vecT vecT::operator+(const vecT &other) const {
    if (n != other.n) throw std::invalid_argument("Row vectors must have same size for +");
    std::vector<double> result(n);
    for (int j = 0; j < n; j++) result[j] = matrixX[0][j] + other.matrixX[0][j];
    return vecT(result);
}
vecT vecT::operator-(const vecT &other) const {
    if (n != other.n) throw std::invalid_argument("Row vectors must have same size for -");
    std::vector<double> result(n);
    for (int j = 0; j < n; j++) result[j] = matrixX[0][j] - other.matrixX[0][j];
    return vecT(result);
}
vecT vecT::operator*(double scalar) const {
    std::vector<double> result(n);
    for (int j = 0; j < n; j++) result[j] = matrixX[0][j] * scalar;
    return vecT(result);
}
double vecT::norm() const {
    double sum = 0.0;
    for (int j = 0; j < n; j++) sum += matrixX[0][j] * matrixX[0][j];
    return std::sqrt(sum);
}

// ---------------- matrix ----------------
matrix::matrix(const std::vector<std::vector<double>> &mat) : Base(mat.size(), mat[0].size()) {
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++)
            matrixX[i][j] = mat[i][j];
}
matrix::matrix(int rows, int cols) : Base(rows, cols) {}

matrix matrix::getMinor(int row,int col) const {
    std::vector<std::vector<double>> minorMat;
    for (int i=0;i<m;i++){
        if(i==row) continue;
        std::vector<double> newRow;
        for(int j=0;j<n;j++){
            if(j==col) continue;
            newRow.push_back(matrixX[i][j]);
        }
        minorMat.push_back(newRow);
    }
    return matrix(minorMat);
}

matrix matrix::operator*(const matrix &other) const {
    if (n != other.m) throw std::invalid_argument("Dimensions do not match");
    matrix result(m, other.n);

    auto worker = [&](int startRow, int endRow){
        for(int i=startRow;i<endRow;i++)
            for(int j=0;j<other.n;j++){
                double sum=0.0;
                for(int k=0;k<n;k++) sum+=matrixX[i][k]*other.matrixX[k][j];
                result.matrixX[i][j]=sum;
            }
    };

    int numThreads = std::thread::hardware_concurrency(); if(numThreads==0) numThreads=4;
    int blockSize = m/numThreads; int remainder=m%numThreads;
    std::vector<std::thread> threads; int currentRow=0;
    for(int t=0;t<numThreads;t++){
        int start=currentRow;
        int end=start+blockSize+(t<remainder?1:0);
        if(start>=end) break;
        threads.emplace_back(worker,start,end);
        currentRow=end;
    }
    for(auto &th:threads) th.join();

    return result;
}
matrix matrix::operator+(const matrix &other) const {
    if(m!=other.m||n!=other.n) throw std::invalid_argument("Matrices must have same dimensions for +");
    matrix result(m,n);
    for(int i=0;i<m;i++)
        for(int j=0;j<n;j++) result.matrixX[i][j]=matrixX[i][j]+other.matrixX[i][j];
    return result;
}
matrix matrix::operator-(const matrix &other) const {
    if(m!=other.m||n!=other.n) throw std::invalid_argument("Matrices must have same dimensions for -");
    matrix result(m,n);
    for(int i=0;i<m;i++)
        for(int j=0;j<n;j++) result.matrixX[i][j]=matrixX[i][j]-other.matrixX[i][j];
    return result;
}
matrix matrix::operator*(double scalar) const {
    matrix result(m,n);
    for(int i=0;i<m;i++)
        for(int j=0;j<n;j++) result.matrixX[i][j]=matrixX[i][j]*scalar;
    return result;
}

double matrix::determinant() const {
    if(m!=n) throw std::invalid_argument("Matrix must be square");
    if(m==1) return matrixX[0][0];
    if(m==2) return matrixX[0][0]*matrixX[1][1]-matrixX[0][1]*matrixX[1][0];

    double det=0.0; std::mutex detMutex;
    std::vector<std::thread> threads;
    for(int j=0;j<n;j++){
        threads.emplace_back([&,j](){
            matrix minorMat=getMinor(0,j);
            double minorDet=minorMat.determinant();
            double contrib=((j%2==0)?1.0:-1.0)*matrixX[0][j]*minorDet;
            std::lock_guard<std::mutex> lock(detMutex);
            det+=contrib;
        });
    }
    for(auto &t:threads) t.join();
    return det;
}

matrix matrix::inverse() const {
    if(m!=n) throw std::invalid_argument("Matrix must be square to invert");
    int size = m;
    std::vector<std::vector<double>> aug(size, std::vector<double>(2*size,0.0));
    for(int i=0;i<size;i++){
        for(int j=0;j<size;j++) aug[i][j]=matrixX[i][j];
        aug[i][size+i]=1.0;
    }

    for(int i=0;i<size;i++){
        int maxRow=i;
        for(int k=i+1;k<size;k++)
            if(std::abs(aug[k][i])>std::abs(aug[maxRow][i])) maxRow=k;
        std::swap(aug[i],aug[maxRow]);

        double pivot=aug[i][i];
        if(pivot==0) throw std::runtime_error("Matrix is singular and cannot be inverted");
        for(int j=0;j<2*size;j++) aug[i][j]/=pivot;

        auto worker=[&](int startRow,int endRow){
            for(int r=startRow;r<endRow;r++){
                if(r==i) continue;
                double factor=aug[r][i];
                for(int c=0;c<2*size;c++) aug[r][c]-=factor*aug[i][c];
            }
        };

        int numThreads=std::thread::hardware_concurrency(); if(numThreads==0) numThreads=4;
        int blockSize=size/numThreads; int remainder=size%numThreads;
        std::vector<std::thread> threads; int currentRow=0;
        for(int t=0;t<numThreads;t++){
            int start=currentRow;
            int end=start+blockSize+(t<remainder?1:0);
            if(start>=end) break;
            threads.emplace_back(worker,start,end);
            currentRow=end;
        }
        for(auto &th:threads) th.join();
    }

    matrix inv(size,size);
    for(int i=0;i<size;i++)
        for(int j=0;j<size;j++)
            inv.matrixX[i][j]=aug[i][j+size];
    return inv;
}

matrix matrix::transpose() const {
    matrix T(n,m);
    for(int i=0;i<m;i++)
        for(int j=0;j<n;j++)
            T.matrixX[j][i]=matrixX[i][j];
    return T;
}

matrix matrix::identity(int size) {
    matrix I(size,size);
    for(int i=0;i<size;i++) I.matrixX[i][i]=1.0;
    return I;
}

// ---------------- Operators ----------------
vec operator*(const matrix &mat,const vec &v){
    if(mat.n!=v.m) throw std::invalid_argument("matrix columns != vector size");
    std::vector<double> result(mat.m,0.0);
    for(int i=0;i<mat.m;i++)
        for(int j=0;j<mat.n;j++)
            result[i]+=mat.matrixX[i][j]*v.matrixX[j][0];
    return vec(result);
}
vecT operator*(const vecT &v,const matrix &mat){
    if(v.n!=mat.m) throw std::invalid_argument("vector size != matrix rows");
    std::vector<double> result(mat.n,0.0);
    for(int j=0;j<mat.n;j++)
        for(int i=0;i<mat.m;i++)
            result[j]+=v.matrixX[0][i]*mat.matrixX[i][j];
    return vecT(result);
}
matrix operator*(const vec &v,const vecT &vT){
    if(v.m!=vT.n) throw std::invalid_argument("Vector sizes do not match for outer product");
    matrix result(v.m,vT.n);
    for(int i=0;i<v.m;i++)
        for(int j=0;j<vT.n;j++)
            result.matrixX[i][j]=v.matrixX[i][0]*vT.matrixX[0][j];
    return result;
}
vec operator*(double scalar,const vec &v){ return v*scalar; }
vecT operator*(double scalar,const vecT &v){ return v*scalar; }
matrix operator*(double scalar,const matrix &mat){ return mat*scalar; }

std::ostream& operator<<(std::ostream &os,const Base &b){
    os << std::fixed << std::setprecision(3);
    for(int i=0;i<b.rows();i++){
        for(int j=0;j<b.cols();j++){
            double val=b.get(i,j);
            if(std::abs(val)<precision) val=0.0;
            os<<std::setw(printWidth)<<val;
        }
        os<<std::endl;
    }
    return os;
}

// ---------------- QR Diagonalization ----------------
void diagonalize(const matrix &A, vecT &eigenvalues, matrix &eigenvectors, int maxIter, double tol){
    if(A.rows()!=A.cols()) throw std::invalid_argument("Matrix must be square for diagonalization");
    int n=A.rows();
    matrix Ak=A;
    matrix V=matrix::identity(n);

    for(int iter=0;iter<maxIter;iter++){
        matrix Q(n,n), R(n,n);
        for(int k=0;k<n;k++){
            vecT ak_col(n);
            for(int i=0;i<n;i++) ak_col.set(0,i,Ak.get(i,k));
            vecT qk=ak_col;

            for(int j=0;j<k;j++){
                vecT qj(n);
                for(int i=0;i<n;i++) qj.set(0,i,Q.get(i,j));
                double rjk=0.0;
                for(int i=0;i<n;i++) rjk+=qj.get(0,i)*ak_col.get(0,i);
                R.set(j,k,rjk);
                for(int i=0;i<n;i++) qk.set(0,i,qk.get(0,i)-rjk*qj.get(0,i));
            }
            double rkk=qk.norm();
            R.set(k,k,rkk);
            for(int i=0;i<n;i++) Q.set(i,k,qk.get(0,i)/rkk);
        }
        Ak=R*Q;
        V=V*Q;

        double offDiag=0.0;
        for(int i=0;i<n;i++)
            for(int j=0;j<n;j++)
                if(i!=j) offDiag+=std::abs(Ak.get(i,j));
        if(offDiag<tol) break;
    }

    eigenvalues=vecT(n);
    for(int i=0;i<n;i++) eigenvalues.set(0,i,Ak.get(i,i));
    eigenvectors=V;
}
