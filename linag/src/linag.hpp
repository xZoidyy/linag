#ifndef LINAG_HPP
#define LINAG_HPP

#include <iostream>
#include <vector>
#include <stdexcept>
#include <thread>
#include <mutex>
#include <iomanip>
#include <cmath>

// Constants
const int printWidth = 10;
const double precision = 1e-5;

// Forward declarations
class vec;
class vecT;
class matrix;

// ---------------- Base ----------------
class Base {
protected:
    int m;
    int n;
    std::vector<std::vector<double>> matrixX;

public:
    Base(int rows = 0, int cols = 0);
    virtual ~Base() = default;

    int rows() const;
    int cols() const;

    void set(int i, int j, double val);
    double get(int i, int j) const;
    void print() const;
};

// ---------------- vec ----------------
class vec : public Base {
public:
    explicit vec(const std::vector<double> &v);
    explicit vec(int size);
    ~vec() override = default;

    vec operator+(const vec &other) const;
    vec operator-(const vec &other) const;
    vec operator*(double scalar) const;
    double norm() const;

    friend vec operator*(const matrix &mat, const vec &v);
    friend matrix operator*(const vec &v, const vecT &vT);
    friend vec operator*(double scalar, const vec &v);
    friend std::ostream& operator<<(std::ostream& os, const Base& b);
};

// ---------------- vecT ----------------
class vecT : public Base {
public:
    explicit vecT(const std::vector<double> &v);
    explicit vecT(int size);
    ~vecT() override = default;

    vecT operator+(const vecT &other) const;
    vecT operator-(const vecT &other) const;
    vecT operator*(double scalar) const;
    double norm() const;

    friend vecT operator*(const vecT &v, const matrix &mat);
    friend matrix operator*(const vec &v, const vecT &vT);
    friend vecT operator*(double scalar, const vecT &v);
    friend std::ostream& operator<<(std::ostream& os, const Base& b);
};

// ---------------- matrix ----------------
class matrix : public Base {
private:
    matrix getMinor(int row, int col) const;

public:
    explicit matrix(const std::vector<std::vector<double>> &mat);
    matrix(int rows, int cols);
    ~matrix() override = default;

    matrix operator*(const matrix &other) const;
    matrix operator+(const matrix &other) const;
    matrix operator-(const matrix &other) const;
    matrix operator*(double scalar) const;
    double determinant() const;
    matrix inverse() const;
    matrix transpose() const;

    static matrix identity(int size);

    friend vec operator*(const matrix &mat, const vec &v);
    friend vecT operator*(const vecT &v, const matrix &mat);
    friend matrix operator*(const vec &v, const vecT &vT);
    friend matrix operator*(double scalar, const matrix &mat);
    friend std::ostream& operator<<(std::ostream& os, const Base& b);
};

// ---------------- Free operators ----------------

// matrix * vec
vec operator*(const matrix &mat, const vec &v);

// vecT * matrix
vecT operator*(const vecT &v, const matrix &mat);

// outer product: vec * vecT = matrix
matrix operator*(const vec &v, const vecT &vT);

// scalar * vec, scalar * vecT, scalar * matrix
vec operator*(double scalar, const vec &v);
vecT operator*(double scalar, const vecT &v);
matrix operator*(double scalar, const matrix &mat);

// easier print in std::cout <<
std::ostream& operator<<(std::ostream& os, const Base& b);

// QR Diagonalization
void diagonalize(const matrix &A, vecT &eigenvalues, matrix &eigenvectors, int maxIter = 1000, double tol = 1e-10);

#endif // LINAG_HPP
