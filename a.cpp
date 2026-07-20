#include <algorithm>
#include <cstdio>
#include <vector>

int a[2000005];

int main() {
  int tt;
  scanf("%d", &tt);
  while (tt--) {
    int n;
    scanf("%d", &n);
    for (int i = 0; i < n; i++) {
      scanf("%d", a + i);
    }
    if (n <= 3) {
      printf("%d\n", n - 1);
      continue;
    }
    int ans = 1, rl = a[1], rr = a[1] + a[1] - a[0];
    for (int i = 2; i < n; i++) {
      int nrr = a[i] + a[i] - a[i + 1];
      if (nrr < rr) {
        ans++;
      } else {
        rl = a[i];
      }
      rr = a[i] + a[i] - a[i - 1];
    }
    ans++;

    printf("%d\n", ans);
  }
}