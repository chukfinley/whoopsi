// AS_state_machine -- recovered from GTS2 NEWTON_W_4.4.1.1.fw via forced disasm

/* WARNING: Removing unreachable block (ram,0x08113524) */
/* WARNING: Globals starting with '_' overlap smaller symbols at the same address */

void FUN_08112c00(uint param_1,int param_2)

{
  byte bVar1;
  byte *pbVar2;
  undefined4 *puVar3;
  undefined1 *puVar4;
  undefined1 uVar5;
  int iVar6;
  int iVar7;
  uint uVar8;
  byte *pbVar9;
  undefined4 uVar10;
  uint uVar11;
  bool bVar12;
  undefined1 auStack_80 [4];
  undefined1 auStack_7c [12];
  undefined1 auStack_70 [12];
  undefined1 auStack_64 [32];
  uint uStack_44;
  char acStack_38 [12];
  uint uStack_2c;
  int iStack_28;
  
  uStack_44 = param_1 / 0x3c;
  uStack_2c = param_1;
  iStack_28 = param_2;
  iVar6 = FUN_080f7a1c();
  iVar7 = FUN_080f7d8c(0x10,0);
  if ((iVar7 == 0) && (iVar7 = FUN_080f7d8c(0x1000,0), iVar7 == 0)) {
    uVar11 = 0;
  }
  else {
    uVar11 = 1;
  }
  pbVar9 = _DAT_0811302c;
  pbVar2 = _DAT_08113028;
  if (_DAT_08113028[0xb] != *_DAT_0811302c) {
    FUN_081880e8();
  }
  pbVar2[0xb] = *pbVar9;
  iVar7 = FUN_080fefb8();
  if (((iVar7 == 0) && (iVar7 = FUN_080ff8c4(), iVar7 == 0)) || (*pbVar9 != 0)) {
    if ((int)((uint)pbVar2[0x28] << 0x1c) < 0) {
                    /* WARNING: Subroutine does not return */
      FUN_0800831c(auStack_80,0x20);
    }
  }
  else {
    iVar7 = FUN_080d3294();
    if (((iVar7 == 0) || (iVar6 == 0)) ||
       ((uVar11 != 0 || (iVar6 = FUN_080ff8a8(0x10), iVar6 != 0)))) {
      if ((int)((uint)pbVar2[0x28] << 0x1c) < 0) {
                    /* WARNING: Subroutine does not return */
        FUN_0800831c(auStack_80,0x20);
      }
    }
    else if (-1 < (int)((uint)pbVar2[0x28] << 0x1c)) {
                    /* WARNING: Subroutine does not return */
      FUN_0800831c(auStack_80,0x20);
    }
  }
  if (pbVar2[8] == 0) {
    if ((int)((uint)pbVar2[0x28] << 0x1a) < 0) {
                    /* WARNING: Subroutine does not return */
      FUN_0800831c(auStack_80,0x20);
    }
  }
  else {
    uVar8 = FUN_080d3294();
    if (((uVar8 & ~uVar11) == 0) || (iVar6 = FUN_08119e74(), iVar6 != 0)) {
      if ((int)((uint)pbVar2[0x28] << 0x1a) < 0) {
                    /* WARNING: Subroutine does not return */
        FUN_0800831c(auStack_80,0x20);
      }
    }
    else if (-1 < (int)((uint)pbVar2[0x28] << 0x1a)) {
                    /* WARNING: Subroutine does not return */
      FUN_0800831c(auStack_80,0x20);
    }
  }
  if (((*_DAT_0811302c != 0) || ((int)((uint)pbVar2[4] << 0x1b) < 0)) &&
     ((int)((uint)pbVar2[4] << 0x1d) < 0)) {
    FUN_08112858(4);
  }
  if ((((int)(char)pbVar2[4] & 1U) != 0) &&
     (((int)(char)pbVar2[4] << 0x1b < 0 || (*(int *)(pbVar2 + 0x20) + 0x1eU <= param_1)))) {
                    /* WARNING: Subroutine does not return */
    FUN_0800831c(auStack_80,0x20);
  }
  FUN_08113c68();
  if (iStack_28 != 0) {
                    /* WARNING: Subroutine does not return */
    FUN_0800831c(auStack_64,0x20);
  }
  pbVar9 = (byte *)thunk_FUN_080f3f08(0x10,0);
  puVar3 = _DAT_08113114;
  bVar1 = *pbVar2;
  if ((int)((uint)bVar1 << 0x1b) < 0) {
    if ((pbVar2[4] & 7) != 0) {
      iVar6 = FUN_080d3294();
      if (iVar6 == 0) {
        if ((int)((uint)pbVar2[0x28] * 0x8000000) < 0) {
          FUN_080ebd20();
                    /* WARNING: Subroutine does not return */
          FUN_0800831c(auStack_70,0x20);
        }
      }
      else if (-1 < (int)((uint)pbVar2[0x28] * 0x8000000)) {
        FUN_080ea2dc();
                    /* WARNING: Subroutine does not return */
        FUN_0800831c(auStack_70,0x20);
      }
    }
    if (((pbVar9 != (byte *)0x0) && ((int)((uint)pbVar2[0x28] << 0x1b) < 0)) &&
       (((3 < pbVar9[2] && ((0x1d < *pbVar9 && (*pbVar9 < 0xf1)))) || (pbVar9[2] == 0)))) {
                    /* WARNING: Subroutine does not return */
      FUN_0800831c(auStack_70,0x20);
    }
    if ((int)((uint)*pbVar2 << 0x1a) < 0) {
      if (*(int *)(pbVar2 + 0x1c) + 0x1eU <= param_1) goto LAB_08112f3c;
      if (pbVar9 != (byte *)0x0) {
                    /* WARNING: Subroutine does not return */
        FUN_0800831c(auStack_70,0x20);
      }
    }
  }
  else {
    if ((int)((uint)bVar1 << 0x1a) < 0) {
      if (*(int *)(pbVar2 + 0x1c) + 0x1eU <= param_1) {
LAB_08112f3c:
        uVar10 = FUN_081a6bc4();
        *puVar3 = uVar10;
        if (*(byte *)((int)puVar3 + 6) == 0) {
          *(undefined1 *)((int)puVar3 + 9) = 0;
          *(undefined1 *)((int)puVar3 + 7) = 3;
          *(undefined1 *)((int)puVar3 + 10) = 2;
                    /* WARNING: Subroutine does not return */
          FUN_0800831c(auStack_80,0x20);
        }
        *(char *)((int)puVar3 + 9) =
             (char)((uint)*(ushort *)(puVar3 + 1) / (uint)*(byte *)((int)puVar3 + 6));
        *(undefined1 *)((int)puVar3 + 7) = 3;
        *(undefined1 *)((int)puVar3 + 10) = 0;
        FUN_081776c4();
                    /* WARNING: Subroutine does not return */
        FUN_0800831c(auStack_7c,0x20);
      }
      bVar12 = pbVar9 == (byte *)0x0;
    }
    else {
      if ((bVar1 & 3) == 0) {
        pbVar2[3] = 0xff;
        if ((pbVar2[0x28] & 1) != 0) {
          *(undefined1 *)(puVar3 + 2) = 0xff;
          *(undefined1 *)((int)puVar3 + 10) = 3;
          FUN_080ebd5c();
                    /* WARNING: Subroutine does not return */
          FUN_0800831c(auStack_80,0x20);
        }
        goto LAB_0811343e;
      }
      if ((iStack_28 == 0) || (*_DAT_08113694 != '\0')) {
        bVar12 = (pbVar2[0x28] & 1) == 0;
        if (!bVar12) {
          iVar6 = FUN_080d3294();
          if (iVar6 == 0) {
            *(undefined1 *)(puVar3 + 2) = 1;
            *(undefined1 *)((int)puVar3 + 10) = 1;
            FUN_080ebd5c();
                    /* WARNING: Subroutine does not return */
            FUN_0800831c(auStack_80,0x20);
          }
          if (param_1 < *(int *)(pbVar2 + 0x1c) + 0x19U) {
            if (((-1 < (int)((uint)pbVar2[4] << 0x1b)) && (uVar11 == 0)) && (*_DAT_08113694 == '\0')
               ) {
              if (pbVar9 == (byte *)0x0) {
                    /* WARNING: Subroutine does not return */
                FUN_0800831c(auStack_80,0x20);
              }
                    /* WARNING: Subroutine does not return */
              FUN_0800831c(auStack_70,0x20);
            }
            *(undefined1 *)(puVar3 + 2) = 2;
            *(undefined1 *)((int)puVar3 + 10) = 3;
            FUN_080ebd5c();
                    /* WARNING: Subroutine does not return */
            FUN_0800831c(auStack_80,0x20);
          }
          *(undefined1 *)(puVar3 + 2) = 3;
          *(undefined1 *)((int)puVar3 + 10) = 2;
          FUN_080ebd5c();
                    /* WARNING: Subroutine does not return */
          FUN_0800831c(auStack_80,0x20);
        }
      }
      else {
        uVar8 = (uint)pbVar2[3];
        bVar12 = true;
        if ((uVar8 != 0) && (bVar12 = true, uVar8 != 0xff)) {
          bVar12 = uStack_44 == uVar8 * (uStack_44 / uVar8);
          do {
            if (!bVar12) goto LAB_0811343e;
            bVar12 = uVar11 == 0;
          } while (!bVar12);
          iVar6 = FUN_080d3294();
          if ((iVar6 != 0) && (iVar6 = FUN_080ff8a8(0x10), iVar6 == 0)) {
            FUN_080ea404();
          }
          goto LAB_0811343e;
        }
      }
    }
    if (!bVar12) {
                    /* WARNING: Subroutine does not return */
      FUN_0800831c(auStack_70,0x20);
    }
  }
LAB_0811343e:
  acStack_38[0] = '\0';
  iVar6 = thunk_FUN_080f3f08(0x20000000,0);
  puVar4 = puRam0811376c;
  if ((int)((uint)*pbVar2 << 0x18) < 0) {
    iVar7 = FUN_080d3294();
    if (iVar7 == 0) {
      if (puVar4[1] == -1) {
        *puVar4 = 1;
                    /* WARNING: Subroutine does not return */
        FUN_0800831c(auStack_80,0x20);
      }
      *puVar4 = 0;
                    /* WARNING: Subroutine does not return */
      FUN_0800831c(auStack_7c,0x20);
    }
    if (param_1 < *(int *)(pbVar2 + 0x2c) + 0x32U) {
      if (iVar6 == 0) {
                    /* WARNING: Subroutine does not return */
        FUN_0800831c(auStack_80,0x20);
      }
                    /* WARNING: Subroutine does not return */
      FUN_0800831c(auStack_7c,0x20);
    }
    if (puVar4[1] == -1) {
      *puVar4 = 2;
                    /* WARNING: Subroutine does not return */
      FUN_0800831c(auStack_80,0x20);
    }
    *puVar4 = 0;
                    /* WARNING: Subroutine does not return */
    FUN_0800831c(auStack_7c,0x20);
  }
  if ((int)((uint)*pbVar2 << 0x19) < 0) {
    if ((iStack_28 == 0) || (*_DAT_08113694 != '\0')) {
      if ((int)((uint)pbVar2[0x28] << 0x1e) < 0) {
        iVar7 = FUN_080d3294();
        if (iVar7 == 0) {
          FUN_080ebd7c();
                    /* WARNING: Subroutine does not return */
          FUN_0800831c(auStack_7c,0x20);
        }
        if (param_1 < *(int *)(pbVar2 + 0x2c) + 0x32U) {
          if ((((pbVar2[4] & 0x1f) == 0) && (uVar11 == 0)) && (*_DAT_08113694 == '\0')) {
            if (iVar6 == 0) {
                    /* WARNING: Subroutine does not return */
              FUN_0800831c(auStack_80,0x20);
            }
                    /* WARNING: Subroutine does not return */
            FUN_0800831c(auStack_7c,0x20);
          }
          FUN_080ebd7c();
                    /* WARNING: Subroutine does not return */
          FUN_0800831c(auStack_7c,0x20);
        }
        FUN_080ebd7c();
        if (puVar4[1] == -1) {
                    /* WARNING: Subroutine does not return */
          FUN_0800831c(auStack_80,0x20);
        }
                    /* WARNING: Subroutine does not return */
        FUN_0800831c(auStack_7c,0x20);
      }
    }
    else {
      func_0x080ffb34(puRam0811376c + 1,acStack_38);
      if (acStack_38[0] == '\0') {
        uVar5 = 0xff;
      }
      else {
        uVar5 = puVar4[1];
      }
      FUN_080da088(uVar5,0);
      bVar12 = uStack_44 == (uint)pbVar2[9] * (uStack_44 / pbVar2[9]);
      do {
        if (!bVar12) {
          return;
        }
        if (uVar11 != 0) {
          return;
        }
        iVar6 = FUN_080d3294();
        if (iVar6 == 0) {
          return;
        }
        iVar6 = FUN_08119e74();
        bVar12 = iVar6 == 0;
      } while (!bVar12);
      FUN_080ea470();
    }
  }
  else if ((int)((uint)pbVar2[0x28] << 0x1e) < 0) {
    puRam0811376c[1] = 0xff;
    *puVar4 = 3;
    FUN_080ebd7c();
                    /* WARNING: Subroutine does not return */
    FUN_0800831c(auStack_80,0x20);
  }
  return;
}


