#include "src/linag.hpp"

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