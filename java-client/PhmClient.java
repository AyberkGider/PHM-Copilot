import java.io.*;
import java.net.URI;
import java.net.http.*;
import java.nio.file.Files;
import java.nio.file.Path;

public class PhmClient {

    // Multipart form-data için ayırıcı (boundary) oluşturur
    private static String boundary() {
        return "----PHMBoundary" + System.currentTimeMillis();
    }

    // Dosyayı API'nin anlayacağı multipart formatına dönüştüren metod
    private static HttpRequest.BodyPublisher ofMimeMultipartData(Path csvPath, String boundary) throws IOException {
        String CRLF = "\r\n";
        byte[] fileBytes = Files.readAllBytes(csvPath);
        ByteArrayOutputStream bos = new ByteArrayOutputStream();

        bos.write(("--" + boundary + CRLF).getBytes());
        bos.write(("Content-Disposition: form-data; name=\"file\"; filename=\"" + csvPath.getFileName() + "\"" + CRLF).getBytes());
        bos.write(("Content-Type: text/csv" + CRLF + CRLF).getBytes());
        bos.write(fileBytes);
        bos.write(CRLF.getBytes());

        bos.write(("--" + boundary + "--" + CRLF).getBytes());

        return HttpRequest.BodyPublishers.ofByteArray(bos.toByteArray());
    }

    public static void main(String[] args) {
        try {
            // Komut satırından dosya yolu gelip gelmediğini kontrol eder
            if (args.length < 1) {
                System.out.println("Kullanım: java PhmClient <csv_dosya_yolu>");
                return;
            }

            Path csvPath = Path.of(args[0]);
            if (!Files.exists(csvPath)) {
                System.out.println("Dosya bulunamadı: " + csvPath);
                return;
            }

            String boundary = boundary();
            // Sunucunun 8001 portunda çalıştığından emin ol
            String url = "http://127.0.0.1:8001/infer?window=20";

            HttpClient client = HttpClient.newHttpClient();
            HttpRequest request = HttpRequest.newBuilder()
                    .uri(URI.create(url))
                    .header("Content-Type", "multipart/form-data; boundary=" + boundary)
                    .POST(ofMimeMultipartData(csvPath, boundary))
                    .build();

            System.out.println("İstek gönderiliyor: " + url);
            HttpResponse<String> response = client.send(request, HttpResponse.BodyHandlers.ofString());

            // Sonuçları ekrana bas
            System.out.println("Durum Kodu: " + response.statusCode());
            System.out.println("API Cevabı:");
            System.out.println(response.body());

        } catch (Exception e) {
            System.err.println("Hata oluştu: " + e.getMessage());
            e.printStackTrace();
        }
    }
}