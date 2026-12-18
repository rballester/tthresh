# Compresses and decompresses a small volume through the command line,
# and checks that the PSNR target is met.
execute_process(
  COMMAND ${TTHRESH} -i ${DATA} -t uchar -s 64 64 64 -p 40 -c ${WORK}/sphere.tthresh -o ${WORK}/sphere.out
  OUTPUT_VARIABLE out RESULT_VARIABLE rc)
message("${out}")
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "tthresh failed")
endif()
if(NOT out MATCHES "psnr = ([0-9.]+)")
  message(FATAL_ERROR "no PSNR reported")
endif()
if(CMAKE_MATCH_1 LESS 40)
  message(FATAL_ERROR "PSNR ${CMAKE_MATCH_1} is below the target")
endif()
file(SIZE ${WORK}/sphere.out size)
if(NOT size EQUAL 262144)
  message(FATAL_ERROR "wrong output size ${size}")
endif()
