#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <string_view>
#include <unordered_map>
#include <algorithm>
#include <cstring>
#include <omp.h>

constexpr size_t MAX_LEN = 16;

int main() {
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

    int nucleos = omp_get_num_procs();
    int num_hilos = std::max(4, nucleos);
    omp_set_num_threads(num_hilos);

    // --- 2. PROCESAMIENTO PARALELO OPENMP (CRONOMETRADO) ---
    double inicio = omp_get_wtime();

    std::unordered_map<std::string_view, int> conteo_global;
    conteo_global.reserve(4096);

    #pragma omp parallel
    {
        std::unordered_map<std::string_view, int> conteo_local;
        conteo_local.reserve(4096);

        #pragma omp for schedule(static)
        for (size_t i = 0; i < total_palabras; ++i) {
            std::string_view sv(&arreglo_palabras[i * MAX_LEN]);
            conteo_local[sv]++;
        }

        #pragma omp critical
        {
            for (const auto& par : conteo_local) {
                conteo_global[par.first] += par.second;
            }
        }
    }

    std::vector<std::pair<std::string, int>> resultados;
    resultados.reserve(conteo_global.size());
    for (const auto& par : conteo_global) {
        resultados.emplace_back(std::string(par.first), par.second);
    }
    std::sort(resultados.begin(), resultados.end());

    double fin = omp_get_wtime();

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
    std::cout << "MODALIDAD: OPENMP\n";
    std::cout << "Nucleos detectados: " << nucleos << " | Hilos usados: " << num_hilos << "\n";
    std::cout << "Total de palabras procesadas: " << total_palabras << "\n";
    std::cout << "Palabras unicas identificadas: " << resultados.size() << "\n";
    std::cout << "Tiempo de procesamiento: " << (fin - inicio) << " segundos\n";
    std::cout << "========================================\n";

    return 0;
}