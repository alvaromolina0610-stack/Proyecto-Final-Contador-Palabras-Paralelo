#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <random>
#include <algorithm>
#include <omp.h>

int main() {
    const size_t TOTAL_PALABRAS = 10500000;
    const size_t TAM_VOCABULARIO = 2500;

    std::vector<std::string> vocabulario;
    vocabulario.reserve(TAM_VOCABULARIO);

    const std::vector<std::string> silabas = {
        "ba", "be", "bi", "bo", "bu", "ca", "co", "cu", "da", "de",
        "di", "do", "fa", "fe", "fi", "fo", "ga", "go", "la", "le",
        "li", "lo", "lu", "ma", "me", "mi", "mo", "mu", "na", "ne",
        "ni", "no", "pa", "pe", "pi", "po", "ra", "re", "ri", "ro",
        "sa", "se", "si", "so", "ta", "te", "ti", "to", "va", "ve"
    };

    for (size_t i = 0; i < TAM_VOCABULARIO; ++i) {
        std::string palabra = silabas[i % 50]
                            + silabas[(i / 50) % 50]
                            + silabas[(i * 7) % 50]
                            + std::to_string(i % 100);
        vocabulario.push_back(palabra);
    }

    std::vector<int> indices(TOTAL_PALABRAS);
    int nucleos = omp_get_num_procs();
    int hilos = std::max(4, nucleos);
    omp_set_num_threads(hilos);

    double inicio = omp_get_wtime();

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        std::mt19937 gen(42 + tid * 1337);
        std::uniform_int_distribution<int> dist(0, static_cast<int>(TAM_VOCABULARIO - 1));

        #pragma omp for schedule(static)
        for (size_t i = 0; i < TOTAL_PALABRAS; ++i) {
            indices[i] = dist(gen);
        }
    }

    double fin = omp_get_wtime();

    std::ofstream archivo("palabras.txt");
    if (!archivo.is_open()) {
        std::cerr << "Error: No se pudo crear el archivo palabras.txt\n";
        return 1;
    }

    std::string buffer_salida;
    buffer_salida.reserve(1024 * 1024 * 16);

    for (size_t i = 0; i < TOTAL_PALABRAS; ++i) {
        buffer_salida += vocabulario[indices[i]];
        buffer_salida += ((i + 1) % 15 == 0) ? '\n' : ' ';

        if (buffer_salida.size() >= 1024 * 1024 * 15) {
            archivo.write(buffer_salida.data(), static_cast<std::streamsize>(buffer_salida.size()));
            buffer_salida.clear();
        }
    }

    if (!buffer_salida.empty()) {
        archivo.write(buffer_salida.data(), static_cast<std::streamsize>(buffer_salida.size()));
    }
    archivo.close();

    std::cout << "========================================\n";
    std::cout << "Archivo 'palabras.txt' generado con exito.\n";
    std::cout << "Total de palabras escritas: " << TOTAL_PALABRAS << "\n";
    std::cout << "Palabras distintas posibles: " << TAM_VOCABULARIO << "\n";
    std::cout << "Hilos OpenMP utilizados: " << hilos << "\n";
    std::cout << "Tiempo de generacion paralela: " << (fin - inicio) << " segundos\n";
    std::cout << "========================================\n";

    return 0;
}