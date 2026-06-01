#include <iostream>
#include <fstream>
#include <string>
#include <omp.h>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <cstdint>

void naive_matmul(float *C, float *A, float *B, uint32_t m, uint32_t n, uint32_t p) {
    // Initialize C to zero
    for (uint32_t i = 0; i < m * p; i++) {
        C[i] = 0.0f;
    }
    
    // C = A * B
    // A is m x n, B is n x p, C is m x p
    for (uint32_t i = 0; i < m; i++) {
        for (uint32_t j = 0; j < p; j++) {
            for (uint32_t k = 0; k < n; k++) {
                C[i * p + j] += A[i * n + k] * B[k * p + j];
            }
        }
    }
}

void blocked_matmul(float *C, float *A, float *B, uint32_t m, uint32_t n, uint32_t p, uint32_t block_size) {
    // Initialize C to zero
    for (uint32_t i = 0; i < m * p; i++) {
        C[i] = 0.0f;
    }
    
    // Blocked matrix multiplication for cache optimization
    // A is m x n, B is n x p, C is m x p
    // Process in blocks of block_size x block_size
    for (uint32_t ii = 0; ii < m; ii += block_size) {
        for (uint32_t jj = 0; jj < p; jj += block_size) {
            for (uint32_t kk = 0; kk < n; kk += block_size) {
                // Process block
                uint32_t i_end = std::min(ii + block_size, m);
                uint32_t j_end = std::min(jj + block_size, p);
                uint32_t k_end = std::min(kk + block_size, n);
                
                for (uint32_t i = ii; i < i_end; i++) {
                    for (uint32_t j = jj; j < j_end; j++) {
                        for (uint32_t k = kk; k < k_end; k++) {
                            C[i * p + j] += A[i * n + k] * B[k * p + j];
                        }
                    }
                }
            }
        }
    }
}

void parallel_matmul(float *C, float *A, float *B, uint32_t m, uint32_t n, uint32_t p) {
    // Initialize C to zero
    for (uint32_t i = 0; i < m * p; i++) {
        C[i] = 0.0f;
    }
    
    // Parallel matrix multiplication using OpenMP
    // A is m x n, B is n x p, C is m x p
    #pragma omp parallel for
    for (uint32_t i = 0; i < m; i++) {
        for (uint32_t j = 0; j < p; j++) {
            for (uint32_t k = 0; k < n; k++) {
                C[i * p + j] += A[i * n + k] * B[k * p + j];
            }
        }
    }
}

bool validate_result(const std::string &result_file, const std::string &reference_file) {
    // Open both files
    std::ifstream result(result_file);
    std::ifstream reference(reference_file);
    
    if (!result.is_open() || !reference.is_open()) {
        std::cerr << "Error opening validation files" << std::endl;
        return false;
    }
    
    // Read dimensions from both files
    uint32_t result_m, result_p, ref_m, ref_p;
    result >> result_m >> result_p;
    reference >> ref_m >> ref_p;
    
    // Check if dimensions match
    if (result_m != ref_m || result_p != ref_p) {
        std::cerr << "Dimension mismatch" << std::endl;
        return false;
    }
    
    uint32_t size = result_m * result_p;
    
    // Read matrix data
    float *result_data = new float[size];
    float *ref_data = new float[size];
    
    for (uint32_t i = 0; i < size; i++) {
        result >> result_data[i];
        reference >> ref_data[i];
    }
    
    // Compare with tolerance for floating point errors
    const float epsilon = 0.1f;  // Increased tolerance for floating point errors
    bool match = true;
    
    for (uint32_t i = 0; i < size; i++) {
        float diff = std::fabs(result_data[i] - ref_data[i]);
        float rel_error = diff / (std::fabs(ref_data[i]) + 1e-6f);  // Relative error
        if (diff > epsilon && rel_error > 0.001f) {  // Allow either absolute or relative error
            match = false;
            break;
        }
    }
    
    delete[] result_data;
    delete[] ref_data;
    
    result.close();
    reference.close();
    
    return match;
}

int main(int argc, char *argv[]) {
    if (argc != 2) {
        std::cerr << "Usage: " << argv[0] << " <case_number>" << std::endl;
        return 1;
    }

    int case_number = std::atoi(argv[1]);
    if (case_number < 0 || case_number > 9) {
        std::cerr << "Case number must be between 0 and 9" << std::endl;
        return 1;
    }

    // Construct file paths
    std::string folder = "data/" + std::to_string(case_number) + "/";
    std::string input0_file = folder + "input0.raw";
    std::string input1_file = folder + "input1.raw";
    std::string result_file = folder + "result.raw";
    std::string reference_file = folder + "output.raw";

    // Read input0.raw (matrix A)
    std::ifstream input0(input0_file);
    if (!input0.is_open()) {
        std::cerr << "Error opening " << input0_file << std::endl;
        return 1;
    }
    
    uint32_t m, n;
    input0 >> m >> n;
    
    float *A = new float[m * n];
    for (uint32_t i = 0; i < m * n; i++) {
        input0 >> A[i];
    }
    input0.close();

    // Read input1.raw (matrix B)
    std::ifstream input1(input1_file);
    if (!input1.is_open()) {
        std::cerr << "Error opening " << input1_file << std::endl;
        delete[] A;
        return 1;
    }
    
    uint32_t n_B, p;
    input1 >> n_B >> p;
    
    if (n != n_B) {
        std::cerr << "Matrix dimension mismatch: A columns != B rows" << std::endl;
        delete[] A;
        return 1;
    }
    
    float *B = new float[n * p];
    for (uint32_t i = 0; i < n * p; i++) {
        input1 >> B[i];
    }
    input1.close();

    // Allocate memory for result matrices
    float *C_naive = new float[m * p];
    float *C_blocked = new float[m * p];
    float *C_parallel = new float[m * p];

    // Measure performance of naive_matmul
    double start_time = omp_get_wtime();
    naive_matmul(C_naive, A, B, m, n, p);
    double naive_time = omp_get_wtime() - start_time;

    // Write naive result to file
    std::ofstream result(result_file);
    if (!result.is_open()) {
        std::cerr << "Error opening " << result_file << " for writing" << std::endl;
        delete[] A;
        delete[] B;
        delete[] C_naive;
        delete[] C_blocked;
        delete[] C_parallel;
        return 1;
    }
    result << m << " " << p << "\n";
    for (uint32_t i = 0; i < m * p; i++) {
        result << C_naive[i];
        if (i < m * p - 1) result << " ";
    }
    result << "\n";
    result.close();

    // Validate naive result
    bool naive_correct = validate_result(result_file, reference_file);
    if (!naive_correct) {
        std::cerr << "Naive result validation failed for case " << case_number << std::endl;
    }

    // Measure performance of blocked_matmul (use block_size = 32 as default)
    start_time = omp_get_wtime();
    blocked_matmul(C_blocked, A, B, m, n, p, 32);
    double blocked_time = omp_get_wtime() - start_time;

    // Write blocked result to file
    result.open(result_file);
    if (!result.is_open()) {
        std::cerr << "Error opening " << result_file << " for writing" << std::endl;
        delete[] A;
        delete[] B;
        delete[] C_naive;
        delete[] C_blocked;
        delete[] C_parallel;
        return 1;
    }
    result << m << " " << p << "\n";
    for (uint32_t i = 0; i < m * p; i++) {
        result << C_blocked[i];
        if (i < m * p - 1) result << " ";
    }
    result << "\n";
    result.close();

    // Validate blocked result
    bool blocked_correct = validate_result(result_file, reference_file);
    if (!blocked_correct) {
        std::cerr << "Blocked result validation failed for case " << case_number << std::endl;
    }

    // Measure performance of parallel_matmul
    start_time = omp_get_wtime();
    parallel_matmul(C_parallel, A, B, m, n, p);
    double parallel_time = omp_get_wtime() - start_time;

    // Write parallel result to file
    result.open(result_file);
    if (!result.is_open()) {
        std::cerr << "Error opening " << result_file << " for writing" << std::endl;
        delete[] A;
        delete[] B;
        delete[] C_naive;
        delete[] C_blocked;
        delete[] C_parallel;
        return 1;
    }
    result << m << " " << p << "\n";
    for (uint32_t i = 0; i < m * p; i++) {
        result << C_parallel[i];
        if (i < m * p - 1) result << " ";
    }
    result << "\n";
    result.close();

    // Validate parallel result
    bool parallel_correct = validate_result(result_file, reference_file);
    if (!parallel_correct) {
        std::cerr << "Parallel result validation failed for case " << case_number << std::endl;
    }

    // Print performance results
    std::cout << "Case " << case_number << " (" << m << "x" << n << "x" << p << "):\n";
    std::cout << "Naive time: " << naive_time << " seconds\n";
    std::cout << "Blocked time: " << blocked_time << " seconds\n";
    std::cout << "Parallel time: " << parallel_time << " seconds\n";
    std::cout << "Blocked speedup: " << (naive_time / blocked_time) << "x\n";
    std::cout << "Parallel speedup: " << (naive_time / parallel_time) << "x\n";

    // Clean up
    delete[] A;
    delete[] B;
    delete[] C_naive;
    delete[] C_blocked;
    delete[] C_parallel;

    return 0;
}