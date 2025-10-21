#include <iostream>
#include <vector>
#include <stdexcept>
#include <thread>
#include <mutex>
#include <iomanip> // for nicer print out of matrices 
#include <iomanip> // for precision print
#include <cmath> // for abs() func

const int printWidth = 10; // print width for matrix
const double precision = 1e-5; // precision in printing 

// forward declaration
class vec;  
class vecT;
class matrix;

class Base {
protected:
    int m; // rows
    int n; // columns
    std::vector<std::vector<double>> matrixX;

public:
    Base(int rows = 0, int cols = 0)
        : m(rows), n(cols), matrixX(rows, std::vector<double>(cols, 0.0)) {} // basic initialization

    virtual ~Base() {}

    // public read only of m and N
    int rows() const { return m; }
    int cols() const { return n; }

    void set(int i, int j, double val) {
        matrixX[i][j] = val;
    }

    double get(int i, int j) const {
        return matrixX[i][j];
    }

    void print() const {
        std::cout << std::fixed << std::setprecision(3);
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
                double val = matrixX[i][j];
                if (std::abs(val) < precision) val = 0.0;  // treat tiny values as zero
                std::cout << matrixX[i][j] << "  ";
            }
            std::cout << std::endl;
        }
    }
};

// Column vector
class vec : public Base {
public:
    explicit vec(const std::vector<double> &v) : Base(v.size(), 1) {
        for (int i = 0; i < m; i++) {
            matrixX[i][0] = v[i];
        }
    }

    explicit vec(int size) : Base(size, 1) {} // Zero-initialized vector of given size

    ~vec() override = default;

    // matrix * vec
    friend vec operator*(const matrix &mat, const vec &v);

    // matrix = vec * vecT
    friend matrix operator*(const vec &v, const vecT &vT);

    // vec + vec
    vec operator+(const vec &other) const {
        if (m != other.m) throw std::invalid_argument("Vectors must have same size for +");
        std::vector<double> result(m);
        for (int i = 0; i < m; i++)
            result[i] = matrixX[i][0] + other.matrixX[i][0];
        return vec(result);
    }

    // vec - vec
    vec operator-(const vec &other) const {
        if (m != other.m) throw std::invalid_argument("Vectors must have same size for -");
        std::vector<double> result(m);
        for (int i = 0; i < m; i++)
            result[i] = matrixX[i][0] - other.matrixX[i][0];
        return vec(result);
    }

    // vec * scalar
    vec operator*(double scalar) const {
        std::vector<double> result(m);
        for (int i = 0; i < m; i++)
            result[i] = matrixX[i][0] * scalar;
        return vec(result);
    }

    // scalar * vec
    friend vec operator*(double scalar, const vec &v) {
        return v * scalar;
    }

    // norm
    double norm() const {
        double sum = 0.0;
        for (int i = 0; i < m; i++) {
            sum += matrixX[i][0] * matrixX[i][0];
        }
        return std::sqrt(sum);
    }

};


// Row vector
class vecT : public Base {
public:
    explicit vecT(const std::vector<double> &v) : Base(1, v.size()) {
        for (int j = 0; j < n; j++) {
            matrixX[0][j] = v[j];
        }
    }

    explicit vecT(int size) : Base(1, size) {} // Zero-initialized row vector


    ~vecT() override = default;

    // vecT * matrix
    friend vecT operator*(const vecT &v, const matrix &mat);

    // matrix = vec * vecT
    friend matrix operator*(const vec &v, const vecT &vT);


    // vecT + vecT
    vecT operator+(const vecT &other) const {
        if (n != other.n) throw std::invalid_argument("Row vectors must have same size for +");
        std::vector<double> result(n);
        for (int j = 0; j < n; j++)
            result[j] = matrixX[0][j] + other.matrixX[0][j];
        return vecT(result);
    }

    // vecT - vecT
    vecT operator-(const vecT &other) const {
        if (n != other.n) throw std::invalid_argument("Row vectors must have same size for -");
        std::vector<double> result(n);
        for (int j = 0; j < n; j++)
            result[j] = matrixX[0][j] - other.matrixX[0][j];
        return vecT(result);
    }

    // vecT * scalar
    vecT operator*(double scalar) const {
        std::vector<double> result(n);
        for (int j = 0; j < n; j++)
            result[j] = matrixX[0][j] * scalar;
        return vecT(result);
    }

    // scalar * vecT
    friend vecT operator*(double scalar, const vecT &v) {
        return v * scalar;
    } 

    // norm
    double norm() const {
        double sum = 0.0;
        for (int j = 0; j < n; j++) {
            sum += matrixX[0][j] * matrixX[0][j];
        }
        return std::sqrt(sum);
    }

};


// Matrix
class matrix : public Base {
private:
    // function that will reduce matrix for determinant calculations using Laplace alg
    matrix getMinor(int row, int col) const {
        std::vector<std::vector<double>> minorMat; // smaller matrix
        for (int i = 0; i < m; i++) {
            if (i == row) continue;
            std::vector<double> newRow;
            for (int j = 0; j < n; j++) {
                if (j == col) continue;
                newRow.push_back(matrixX[i][j]);
            }
            minorMat.push_back(newRow);
        }
        return matrix(minorMat);
    }

public:
    explicit matrix(const std::vector<std::vector<double>> &mat)
        : Base(mat.size(), mat[0].size()) {
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
                matrixX[i][j] = mat[i][j];
            }
        }
    }
    // Constructor for empty matrix of given size
    matrix(int rows, int cols) : Base(rows, cols) {}

    ~matrix() override = default;

    // matrix * vec
    friend vec operator*(const matrix &mat, const vec &v);

    // vecT * matrix
    friend vecT operator*(const vecT &v, const matrix &mat);

    // matrix = vec * vecT
    friend matrix operator*(const vec &v, const vecT &vT);

    matrix operator*(const matrix &other) const {
        if (n != other.m) throw std::invalid_argument("Dimensions do not match");

        matrix result(std::vector<std::vector<double>>(m, std::vector<double>(other.n, 0.0)));

        auto worker = [&](int startRow, int endRow) {
            for (int i = startRow; i < endRow; i++) {
                for (int j = 0; j < other.n; j++) {
                    double sum = 0.0;
                    for (int k = 0; k < n; k++)
                        sum += matrixX[i][k] * other.matrixX[k][j];
                    result.matrixX[i][j] = sum;
                }
            }
        };

        int numThreads = std::thread::hardware_concurrency();
        if (numThreads == 0) numThreads = 4;

        int blockSize = m / numThreads;
        int remainder = m % numThreads;

        std::vector<std::thread> threads;
        int currentRow = 0;

        for (int t = 0; t < numThreads; t++) {
            int start = currentRow;
            int end = start + blockSize + (t < remainder ? 1 : 0);
            if (start >= end) break;
            threads.emplace_back(worker, start, end);
            currentRow = end;
        }

        for (auto &th : threads) th.join();

        return result;
    }


    // matrix + matrix
    matrix operator+(const matrix &other) const {
        if (m != other.m || n != other.n)
            throw std::invalid_argument("Matrices must have same dimensions for +");
        
        std::vector<std::vector<double>> resultMat(m, std::vector<double>(n));
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                resultMat[i][j] = matrixX[i][j] + other.matrixX[i][j];
        return matrix(resultMat);
    }

    // matrix - matrix
    matrix operator-(const matrix &other) const {
        if (m != other.m || n != other.n)
            throw std::invalid_argument("Matrices must have same dimensions for -");
        
        std::vector<std::vector<double>> resultMat(m, std::vector<double>(n));
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                resultMat[i][j] = matrixX[i][j] - other.matrixX[i][j];
        return matrix(resultMat);
    }

    //matrix * scalar
    matrix operator*(double scalar) const {
        std::vector<std::vector<double>> resultMat(m, std::vector<double>(n));
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                resultMat[i][j] = matrixX[i][j] * scalar;
        return matrix(resultMat);
    }

    // scalar * matrix
    friend matrix operator*(double scalar, const matrix &mat) {
        return mat * scalar; // reuse member operator*
    }

    // get determinant of matrix
    double determinant() const {
        if (m != n) // needs to be square matrix
            throw std::invalid_argument("Matrix must be square");

        // Base cases for determinant
        if (m == 1) return matrixX[0][0];
        if (m == 2) return matrixX[0][0]*matrixX[1][1] - matrixX[0][1]*matrixX[1][0];

        // Shared variable for the result - needs to be take care of using mutex
        double det = 0.0;
        std::mutex detMutex;

        std::vector<std::thread> threads;

        for (int j = 0; j < n; j++) {
            // Capture j and "this" safely
            threads.emplace_back([&, j]() { // captures j by value, and everything else by reference
                matrix minorMat = getMinor(0, j);
                double minorDet = minorMat.determinant(); // recursively compute minor matrices and its determinants
                double contribution = ((j % 2 == 0) ? 1.0 : -1.0) * matrixX[0][j] * minorDet;

                // Lock before modifying shared det - mutex
                std::lock_guard<std::mutex> lock(detMutex);
                det += contribution;
            });
        }

        // Wait for all threads to finish
        for (auto &t : threads) t.join();

        return det;
    }

    // Gauss - Jordan elimination to compute inverse matrix
    matrix inverse() const {
        if (m != n)
            throw std::invalid_argument("Matrix must be square to invert.");

        int size = m;
        // Create augmented matrix [A | I]
        std::vector<std::vector<double>> aug(size, std::vector<double>(2*size, 0.0));
        for (int i = 0; i < size; ++i) {
            for (int j = 0; j < size; ++j)
                aug[i][j] = matrixX[i][j];
            aug[i][size + i] = 1.0; // identity matrix
        }

        for (int i = 0; i < size; ++i) {
            // Partial pivoting
            int maxRow = i;
            for (int k = i+1; k < size; ++k)
                if (std::abs(aug[k][i]) > std::abs(aug[maxRow][i]))
                    maxRow = k;
            std::swap(aug[i], aug[maxRow]);

            double pivot = aug[i][i];
            if (pivot == 0)
                throw std::runtime_error("Matrix is singular and cannot be inverted.");

            // Normalize pivot row
            for (int j = 0; j < 2*size; ++j)
                aug[i][j] /= pivot;

            // Threaded elimination for all other rows
            auto worker = [&](int startRow, int endRow) {
                for (int r = startRow; r < endRow; ++r) {
                    if (r == i) continue;
                    double factor = aug[r][i];
                    for (int c = 0; c < 2*size; ++c)
                        aug[r][c] -= factor * aug[i][c];
                }
            };

            int numThreads = std::thread::hardware_concurrency();
            if (numThreads == 0) numThreads = 4;
            int blockSize = size / numThreads;
            int remainder = size % numThreads;

            std::vector<std::thread> threads;
            int currentRow = 0;
            for (int t = 0; t < numThreads; ++t) {
                int start = currentRow;
                int end = start + blockSize + (t < remainder ? 1 : 0);
                if (start >= end) break;
                threads.emplace_back(worker, start, end);
                currentRow = end;
            }

            for (auto &th : threads)
                th.join();
        }

        // Extract inverse from augmented matrix
        std::vector<std::vector<double>> inv(size, std::vector<double>(size));
        for (int i = 0; i < size; ++i)
            for (int j = 0; j < size; ++j)
                inv[i][j] = aug[i][j + size];

        return matrix(inv);
    }

    // Transpose of matrix
    matrix transpose() const {
        matrix T(n, m);
        auto worker = [&](int startRow, int endRow) {
            for (int i = startRow; i < endRow; i++) {
                for (int j = 0; j < m; j++) {
                    T.matrixX[i][j] = matrixX[j][i];
                }
            }
        };

        int numThreads = std::thread::hardware_concurrency();
        if (numThreads == 0) numThreads = 4;
        int blockSize = n / numThreads;
        int remainder = n % numThreads;

        std::vector<std::thread> threads;
        int currentRow = 0;

        for (int t = 0; t < numThreads; t++) {
            int start = currentRow;
            int end = start + blockSize + (t < remainder ? 1 : 0);
            if (start >= end) break;
            threads.emplace_back(worker, start, end);
            currentRow = end;
        }
        for (auto &th : threads) th.join();

        return T;
    }

    // Identity matrix
    static matrix identity(int size) {
        matrix I(size, size);
        auto worker = [&](int startRow, int endRow) {
            for (int i = startRow; i < endRow; i++) {
                I.matrixX[i][i] = 1.0;
            }
        };

        int numThreads = std::thread::hardware_concurrency();
        if (numThreads == 0) numThreads = 4;
        int blockSize = size / numThreads;
        int remainder = size % numThreads;

        std::vector<std::thread> threads;
        int currentRow = 0;

        for (int t = 0; t < numThreads; t++) {
            int start = currentRow;
            int end = start + blockSize + (t < remainder ? 1 : 0);
            if (start >= end) break;
            threads.emplace_back(worker, start, end);
            currentRow = end;
        }
        for (auto &th : threads) th.join();

        return I;
    }



};

// matrix * vec
vec operator*(const matrix &mat, const vec &v) {
    if (mat.n != v.m) throw std::invalid_argument("matrix columns != vector size");
    std::vector<double> result(mat.m, 0.0);
    for (int i = 0; i < mat.m; i++)
        for (int j = 0; j < mat.n; j++)
            result[i] += mat.matrixX[i][j] * v.matrixX[j][0];
    return vec(result);
}

// vecT * matrix
vecT operator*(const vecT &v, const matrix &mat) {
    if (v.n != mat.m) throw std::invalid_argument("vector size != matrix rows");
    std::vector<double> result(mat.n, 0.0);
    for (int j = 0; j < mat.n; j++)
        for (int i = 0; i < mat.m; i++)
            result[j] += v.matrixX[0][i] * mat.matrixX[i][j];
    return vecT(result);
}

// matrix = vec * vecT
matrix operator*(const vec &v, const vecT &vT) {
    if (v.m != vT.n) // optional check
        throw std::invalid_argument("Vector sizes do not match for outer product");

    std::vector<std::vector<double>> result(v.m, std::vector<double>(vT.n, 0.0));
    for (int i = 0; i < v.m; i++)
        for (int j = 0; j < vT.n; j++)
            result[i][j] = v.matrixX[i][0] * vT.matrixX[0][j];
    return matrix(result);
}

// easier print in std::cout <<
std::ostream& operator<<(std::ostream& os, const Base& b) {
    std::cout << std::fixed << std::setprecision(3);
    const int width = printWidth; // width of each column
    for (int i = 0; i < b.rows(); i++) {
        for (int j = 0; j < b.cols(); j++) {
            double val = b.get(i, j);
            if (std::abs(val) < precision) val = 0.0;  // treat tiny values as zero
            os << std::setw(width) << val;
        }
        os << std::endl;
    }
    return os;
}

// QR Diagonalization for a square matrix
// Returns eigenvalues as vecT (row vector) and eigenvectors as std::vector<vec> (columns)
void diagonalize(const matrix &A, vecT &eigenvalues, matrix &eigenvectors, int maxIter = 1000, double tol = 1e-10) {
    if (A.rows() != A.cols())
        throw std::invalid_argument("Matrix must be square for diagonalization");

    int n = A.rows();
    matrix Ak = A;                  // Copy of A for iterations
    matrix V = matrix::identity(n); // Accumulate eigenvectors

    for (int iter = 0; iter < maxIter; iter++) {
        // QR decomposition via Gram-Schmidt
        matrix Q(std::vector<std::vector<double>>(n, std::vector<double>(n, 0.0)));
        matrix R(std::vector<std::vector<double>>(n, std::vector<double>(n, 0.0)));

        for (int k = 0; k < n; k++) {
            vecT ak_col(n);
            for (int i = 0; i < n; i++)
                ak_col.set(0, i, Ak.get(i, k));

            vecT qk = ak_col;

            for (int j = 0; j < k; j++) {
                vecT qj(n);
                for (int i = 0; i < n; i++)
                    qj.set(0, i, Q.get(i, j));

                double rjk = 0.0;
                for (int i = 0; i < n; i++)
                    rjk += qj.get(0, i) * ak_col.get(0, i);

                R.set(j, k, rjk);

                for (int i = 0; i < n; i++)
                    qk.set(0, i, qk.get(0, i) - rjk * qj.get(0, i));
            }

            double rkk = qk.norm(); // use member function
            R.set(k, k, rkk);

            for (int i = 0; i < n; i++)
                Q.set(i, k, qk.get(0, i) / rkk);
        }

        // Ak+1 = R * Q
        Ak = R * Q;
        V = V * Q;

        // Check convergence: sum of off-diagonal elements
        double offDiag = 0.0;
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                if (i != j) offDiag += std::abs(Ak.get(i, j));

        if (offDiag < tol) break;
    }

    // Eigenvalues as vecT (row vector)
    eigenvalues = vecT(n);
    for (int i = 0; i < n; i++)
        eigenvalues.set(0, i, Ak.get(i, i));  // diagonal of Ak

    // Eigenvectors as matrix (columns of V)
    eigenvectors = matrix(n, n);  // initialize n x n matrix
    for (int k = 0; k < n; k++) { // for each eigenvector
        for (int i = 0; i < n; i++) {
            eigenvectors.set(i, k, V.get(i, k)); // i-th component of k-th eigenvector
        }
    }
}

int main() {
    
    // Example 2x2 symmetric matrix
    std::vector<std::vector<double>> data = {
        {4, 1},
        {1, 3}
    };

    matrix B(data);
    matrix A = (8*B + 3*B)*B;

    std::cout << "Original matrix A:\n" << A << std::endl;

    vecT eigenvalues(2);
    matrix eigenvectors(2,2);

    // Diagonalize
    diagonalize(A, eigenvalues, eigenvectors);

    std::cout << "Eigenvalues (row vector):\n" << eigenvalues << std::endl;
    std::cout << "Eigenvectors (columns correspond to eigenvalues):\n" << eigenvectors << std::endl;

    return 0;
}
