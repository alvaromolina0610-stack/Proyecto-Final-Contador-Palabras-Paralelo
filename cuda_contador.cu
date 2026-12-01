#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <cuda_runtime.h>

constexpr size_t MAX_LEN = 16;
constexpr unsigned int TABLE_SIZE = 131072; // 2^17 slots

struct HashEntry {
    unsigned long long w1;
    unsigned long long w2;
    unsigned int count;
    int state; // 0 = vacio, 1 = escribiendo, 2 = listo
};

__device__ __forceinline__ void cargar_palabra_128(const char* ptr, unsigned long long& w1, unsigned long long& w2) {
    w1 = 0ULL;
    w2 = 0ULL;
    const unsigned char* uptr = reinterpret_cast<const unsigned char*>(ptr);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        w1 |= (static_cast<unsigned long long>(uptr[i]) << (i * 8));
        w2 |= (static_cast<unsigned long long>(uptr[i + 8]) << (i * 8));
    }
}

__global__ void contar_palabras_kernel(const char* __restrict__ d_palabras, size_t total_palabras, HashEntry* d_tabla) {
    size_t idx_global = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = blockDim.x * gridDim.x;

    for (size_t i = idx_global; i < total_palabras; i += stride) {
        unsigned long long w1, w2;
        cargar_palabra_128(&d_palabras[i * MAX_LEN], w1, w2);

        unsigned long long h = (w1 * 1099511628211ULL) ^ (w2 * 14695981039346656037ULL);
        unsigned int slot = static_cast<unsigned int>(h) & (TABLE_SIZE - 1);

        bool insertado = false;
        while (!insertado) {
            int st = atomicCAS(&d_tabla[slot].state, 0, 1);
            if (st == 0) {
                d_tabla[slot].w1 = w1;
                d_tabla[slot].w2 = w2;
                __threadfence();
                atomicExch(&d_tabla[slot].state, 2);
                atomicAdd(&d_tabla[slot].count, 1U);
                insertado = true;
            } else if (st == 2) {
                unsigned long long slot_w1 = atomicOr(&d_tabla[slot].w1, 0ULL);
                unsigned long long slot_w2 = atomicOr(&d_tabla[slot].w2, 0ULL);
                if (slot_w1 == w1 && slot_w2 == w2) {
                    atomicAdd(&d_tabla[slot].count, 1U);
                    insertado = true;
                } else {
                    slot = (slot + 1) & (TABLE_SIZE - 1);
                }
            }
        }
    }
}

int main() {
    int deviceCount = 0;
    cudaGetDeviceCount(&deviceCount);
    if (deviceCount == 0) {
        std::cerr << "Error: No se detecto ninguna GPU compatible con CUDA.\n";
        return 1;
    }

    // --- 1. LECTURA DEL ARCHIVO AL ARREGLO (FUERA DEL CRONOMETRO) ---
    std::ifstream archivo("palabras.txt");
    if (!archivo.is_open()) {
        std::cerr << "Error: No se pudo abrir palabras.txt\n";
        return 1;
    }

    std::vector<char> arreglo_palabras;
    arreglo_palabras.reserve(11000000 * MAX_LEN);

    std::string palabra_tmp;
    size_t total_palabras = 0;
    while (archivo >> palabra_tmp) {
        size_t offset = total_palabras * MAX_LEN;
        arreglo_palabras.resize(offset + MAX_LEN, '\0');
        std::strncpy(&arreglo_palabras[offset], palabra_tmp.c_str(), MAX_LEN - 1);
        total_palabras++;
    }
    archivo.close();

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);

    size_t bytes_palabras = total_palabras * MAX_LEN;
    size_t bytes_tabla = TABLE_SIZE * sizeof(HashEntry);

    char* d_palabras = nullptr;
    HashEntry* d_tabla = nullptr;
    cudaMalloc(&d_palabras, bytes_palabras);
    cudaMalloc(&d_tabla, bytes_tabla);

    // --- 2. PROCESAMIENTO EN GPU CUDA (CRONOMETRADO) ---
    auto inicio = std::chrono::high_resolution_clock::now();

    cudaMemset(d_tabla, 0, bytes_tabla);
    cudaMemcpy(d_palabras, arreglo_palabras.data(), bytes_palabras, cudaMemcpyHostToDevice);

    int hilos_por_bloque = 256;
    int num_bloques = std::min(static_cast<size_t>(4096), (total_palabras + hilos_por_bloque - 1) / hilos_por_bloque);

    contar_palabras_kernel<<<num_bloques, hilos_por_bloque>>>(d_palabras, total_palabras, d_tabla);
    cudaDeviceSynchronize();

    std::vector<HashEntry> h_tabla(TABLE_SIZE);
    cudaMemcpy(h_tabla.data(), d_tabla, bytes_tabla, cudaMemcpyDeviceToHost);

    std::vector<std::pair<std::string, int>> resultados;
    for (unsigned int i = 0; i < TABLE_SIZE; ++i) {
        if (h_tabla[i].state == 2 && h_tabla[i].count > 0) {
            char buf[MAX_LEN + 1] = {0};
            for (int b = 0; b < 8; ++b) {
                buf[b] = static_cast<char>((h_tabla[i].w1 >> (b * 8)) & 0xFF);
                buf[b + 8] = static_cast<char>((h_tabla[i].w2 >> (b * 8)) & 0xFF);
            }
            resultados.emplace_back(std::string(buf), static_cast<int>(h_tabla[i].count));
        }
    }
    std::sort(resultados.begin(), resultados.end());

    auto fin = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> duracion = fin - inicio;

    cudaFree(d_palabras);
    cudaFree(d_tabla);

    // --- 3. IMPRESION DE RESULTADOS (FUERA DEL CRONOMETRO) ---
    for (const auto& par : resultados) {
        std::cout << par.first << ": " << par.second << "\n";
    }
    std::cout << "========================================\n";
    std::cout << "Equipo: Equipo 05\n";
    std::cout << "Integrantes:\n";
    std::cout << "  - Longoria Flores Cesar\n";
    std::cout << "  - Molina Alvarado Alvaro Moises\n";
    std::cout << "  - Pantoja Araiza Ismael\n";
    std::cout << "----------------------------------------\n";
    std::cout << "MODALIDAD: CUDA (GPU)\n";
    std::cout << "GPU utilizada: " << prop.name << "\n";
    std::cout << "Total de palabras procesadas: " << total_palabras << "\n";
    std::cout << "Palabras unicas identificadas: " << resultados.size() << "\n";
    std::cout << "Tiempo de procesamiento: " << duracion.count() << " segundos\n";
    std::cout << "========================================\n";

    return 0;
}
